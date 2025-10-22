import os
import uuid
from datetime import datetime
from typing import List, Dict, Any
import cv2
import numpy as np
from azure.storage.blob import BlobServiceClient
from sqlalchemy import text
from ..common.logger import setup_logger
from ..common.azure_client import AzureClientManager
from ..common.models import BoundingBox
from .models import (
    AugmentationConfig, DataSplit, ImageSpecs, DatasetMetadata, 
    QualityMetrics, SplitType, ExportFormat
)
from .augmentor import DataAugmentor
from .splitter import DataSplitter
from .exporter import MLFormatExporter

class GoldProcessor:
    def __init__(self, storage_account: str, images_container: str, labels_container: str,
                 gold_container: str, sql_server: str, sql_database: str, 
                 class_names: Dict[int, str], gold_config: Dict):
        self.logger = setup_logger(__name__)
        self.azure_client = AzureClientManager()
        self.storage_account = storage_account
        self.images_container = images_container
        self.labels_container = labels_container
        self.gold_container = gold_container
        self.blob_client = self.azure_client.get_blob_client(storage_account)
        self.sql_engine = self.azure_client.get_sql_engine(sql_server, sql_database)
        self.class_names = class_names
        
        # Initialize configuration objects
        aug_config = gold_config.get('augmentation', {})
        self.augmentation_config = AugmentationConfig(
            rotation_range=aug_config.get('rotation_range', 15.0),
            brightness_range=tuple(aug_config.get('brightness_range', [0.8, 1.2])),
            contrast_range=tuple(aug_config.get('contrast_range', [0.8, 1.2])),
            horizontal_flip=aug_config.get('horizontal_flip', True),
            vertical_flip=aug_config.get('vertical_flip', False),
            zoom_range=aug_config.get('zoom_range', 0.1),
            noise_factor=aug_config.get('noise_factor', 0.02)
        )
        
        split_config = gold_config.get('data_split', {})
        self.split_config = DataSplit(
            train_ratio=split_config.get('train_ratio', 0.7),
            validation_ratio=split_config.get('validation_ratio', 0.2),
            test_ratio=split_config.get('test_ratio', 0.1),
            random_seed=split_config.get('random_seed', 42)
        )
        
        img_specs = gold_config.get('image_specs', {})
        self.image_specs = ImageSpecs(
            target_size=tuple(img_specs.get('target_size', [640, 640])),
            format=img_specs.get('format', 'RGB'),
            normalization=img_specs.get('normalization', 'imagenet')
        )
        
        self.dataset_version = gold_config.get('dataset_version', 'v1.0.0')
        self.export_formats = gold_config.get('export_formats', ['yolo'])
        
        # Initialize processors
        self.augmentor = DataAugmentor(self.augmentation_config)
        self.splitter = DataSplitter(self.split_config)
        self.exporter = MLFormatExporter(self.blob_client, self.gold_container, self.class_names)
        
    def setup_gold_container(self):
        """Create gold container if it doesn't exist"""
        try:
            self.blob_client.create_container(self.gold_container)
            self.logger.info(f"Created gold container: {self.gold_container}")
        except Exception:
            self.logger.info(f"Gold container already exists: {self.gold_container}")
    
    def process_to_gold_layer(self) -> str:
        """Main processing pipeline for gold layer"""
        
        self.logger.info("Starting gold layer processing")
        
        # Setup container
        self.setup_gold_container()
        
        # Load processed data from silver layer
        image_data = self._load_silver_data()
        
        if not image_data:
            self.logger.error("No data found in silver layer")
            return ""
        
        # Validate data quality
        quality_metrics = self._validate_data_quality(image_data)
        self._save_quality_metrics(quality_metrics)
        
        # Split data
        splits = self.splitter.split_data_stratified(image_data)
        
        # Process and augment each split
        processed_splits = {}
        for split_type, images in splits.items():
            processed_splits[split_type] = self._process_split(split_type, images)
        
        # Export in requested formats
        export_paths = []
        for format_name in self.export_formats:
            if format_name.lower() == 'yolo':
                path = self.exporter.export_yolo_format(processed_splits, self.dataset_version)
                export_paths.append(path)
            elif format_name.lower() == 'coco':
                path = self.exporter.export_coco_format(processed_splits, self.dataset_version)
                export_paths.append(path)
        
        # Create and export metadata
        metadata = self._create_dataset_metadata(processed_splits, export_paths)
        metadata_path = self.exporter.export_metadata(metadata, export_paths)
        
        self.logger.info(f"Gold layer processing completed. Dataset version: {self.dataset_version}")
        return metadata_path
    
    def _load_silver_data(self) -> List[Dict]:
        """Load processed data from silver layer SQL tables"""
        
        query = text("""
            SELECT 
                i.id as image_id,
                i.name as image_name,
                i.url as image_url,
                i.size as image_size,
                i.width as image_width,
                i.height as image_height,
                l.id as label_id,
                l.class_id,
                l.class_name,
                l.x_center,
                l.y_center,
                l.width as bbox_width,
                l.height as bbox_height
            FROM images i
            LEFT JOIN labels l ON i.id = l.image_id
            ORDER BY i.id
        """)
        
        with self.sql_engine.connect() as conn:
            results = conn.execute(query).fetchall()
        
        # Group results by image
        images_dict = {}
        for row in results:
            image_id = row.image_id
            
            if image_id not in images_dict:
                images_dict[image_id] = {
                    'id': image_id,
                    'name': row.image_name,
                    'url': row.image_url,
                    'size': row.image_size,
                    'width': row.image_width,
                    'height': row.image_height,
                    'labels': []
                }
            
            # Add label if exists
            if row.label_id:
                bbox = BoundingBox(
                    class_id=row.class_id,
                    x_center=row.x_center,
                    y_center=row.y_center,
                    width=row.bbox_width,
                    height=row.bbox_height
                )
                images_dict[image_id]['labels'].append(bbox)
        
        return list(images_dict.values())
    
    def _process_split(self, split_type: SplitType, images: List[Dict]) -> List[Dict]:
        """Process images for a specific split (augment if training)"""
        
        processed_images = []
        
        for image_info in images:
            # Download original image
            image_blob = self.blob_client.get_blob_client(
                container=self.images_container,
                blob=image_info['name']
            )
            
            image_data = image_blob.download_blob().readall()
            image_array = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
            
            labels = image_info.get('labels', [])
            
            # Apply augmentation for training data
            if split_type == SplitType.TRAIN:
                # Original image
                processed_images.append({
                    **image_info,
                    'processed_id': str(uuid.uuid4()),
                    'augmentation_applied': ['original']
                })
                
                # Create augmented versions (2-3 per image)
                for i in range(2):
                    aug_image, aug_labels = self.augmentor.augment_image_and_labels(image_array, labels)
                    
                    # Resize to target size
                    final_image, final_labels = self.augmentor.resize_image_and_labels(
                        aug_image, aug_labels, self.image_specs.target_size
                    )
                    
                    processed_images.append({
                        **image_info,
                        'processed_id': str(uuid.uuid4()),
                        'labels': final_labels,
                        'augmentation_applied': ['augmented', 'resized']
                    })
            else:
                # Just resize for validation/test
                final_image, final_labels = self.augmentor.resize_image_and_labels(
                    image_array, labels, self.image_specs.target_size
                )
                
                processed_images.append({
                    **image_info,
                    'processed_id': str(uuid.uuid4()),
                    'labels': final_labels,
                    'augmentation_applied': ['resized']
                })
        
        return processed_images
    
    def _validate_data_quality(self, image_data: List[Dict]) -> QualityMetrics:
        """Validate data quality and create metrics"""
        
        total_images = len(image_data)
        valid_images = 0
        corrupted_images = 0
        issues_found = []
        
        class_distribution = {}
        total_size = 0
        
        for image_info in image_data:
            if image_info.get('size', 0) > 0:
                valid_images += 1
                total_size += image_info['size']
                
                # Count labels by class
                for label in image_info.get('labels', []):
                    class_id = label.class_id
                    class_name = self.class_names.get(class_id, f"unknown_{class_id}")
                    class_distribution[class_name] = class_distribution.get(class_name, 0) + 1
            else:
                corrupted_images += 1
                issues_found.append(f"Corrupted image: {image_info.get('name', 'unknown')}")
        
        avg_size = total_size / valid_images if valid_images > 0 else 0
        
        return QualityMetrics(
            id=str(uuid.uuid4()),
            total_images=total_images,
            valid_images=valid_images,
            corrupted_images=corrupted_images,
            class_distribution=class_distribution,
            avg_image_size=avg_size,
            dataset_version=self.dataset_version,
            issues_found=issues_found
        )
    
    def _save_quality_metrics(self, metrics: QualityMetrics):
        """Save quality metrics to database"""
        
        # Create table if not exists
        create_table_query = text("""
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='data_quality_metrics' AND xtype='U')
            CREATE TABLE data_quality_metrics (
                id NVARCHAR(50) PRIMARY KEY,
                total_images INT,
                valid_images INT,
                corrupted_images INT,
                class_distribution NVARCHAR(MAX),
                avg_image_size FLOAT,
                dataset_version NVARCHAR(50),
                issues_found NVARCHAR(MAX),
                created_at DATETIME2 DEFAULT GETDATE()
            )
        """)
        
        insert_query = text("""
            INSERT INTO data_quality_metrics 
            (id, total_images, valid_images, corrupted_images, class_distribution, 
             avg_image_size, dataset_version, issues_found)
            VALUES (:id, :total_images, :valid_images, :corrupted_images, 
                    :class_distribution, :avg_image_size, :dataset_version, :issues_found)
        """)
        
        with self.sql_engine.connect() as conn:
            conn.execute(create_table_query)
            conn.execute(insert_query, {
                'id': metrics.id,
                'total_images': metrics.total_images,
                'valid_images': metrics.valid_images,
                'corrupted_images': metrics.corrupted_images,
                'class_distribution': str(metrics.class_distribution),
                'avg_image_size': metrics.avg_image_size,
                'dataset_version': metrics.dataset_version,
                'issues_found': str(metrics.issues_found)
            })
            conn.commit()
    
    def _create_dataset_metadata(self, splits: Dict[SplitType, List[Dict]], 
                                export_paths: List[str]) -> DatasetMetadata:
        """Create metadata object for the dataset"""
        
        total_samples = {split.value: len(images) for split, images in splits.items()}
        
        # Calculate overall class distribution
        all_labels = []
        for images in splits.values():
            for image_info in images:
                all_labels.extend([
                    self.class_names.get(label.class_id, f"unknown_{label.class_id}")
                    for label in image_info.get('labels', [])
                ])
        
        from collections import Counter
        class_distribution = dict(Counter(all_labels))
        
        augmentations_applied = []
        if self.augmentation_config.horizontal_flip:
            augmentations_applied.append("horizontal_flip")
        if self.augmentation_config.rotation_range > 0:
            augmentations_applied.append("rotation")
        if self.augmentation_config.brightness_range != (1.0, 1.0):
            augmentations_applied.append("brightness")
        if self.augmentation_config.contrast_range != (1.0, 1.0):
            augmentations_applied.append("contrast")
        
        return DatasetMetadata(
            version=self.dataset_version,
            total_samples=total_samples,
            class_distribution=class_distribution,
            image_specs=self.image_specs,
            augmentations_applied=augmentations_applied,
            split_ratios=self.split_config,
            created_at=datetime.now().isoformat()
        )