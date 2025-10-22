import json
import os
from datetime import datetime
from typing import List, Dict, Any
from azure.storage.blob import BlobServiceClient
from ..common.logger import setup_logger
from ..common.models import BoundingBox
from .models import SplitType, ExportFormat, DatasetMetadata

class MLFormatExporter:
    def __init__(self, blob_client: BlobServiceClient, gold_container: str, class_names: Dict[int, str]):
        self.blob_client = blob_client
        self.gold_container = gold_container
        self.class_names = class_names
        self.logger = setup_logger(__name__)
        
    def export_yolo_format(self, splits: Dict[SplitType, List[Dict]], dataset_version: str) -> str:
        """Export in YOLOv8/YOLOv11 format"""
        
        self.logger.info("Exporting dataset in YOLO format")
        
        # Create YOLO directory structure
        base_path = f"yolo_v{dataset_version}"
        
        for split_type, images in splits.items():
            split_name = split_type.value
            
            # Export images and labels for each split
            for image_info in images:
                image_name = image_info['name']
                labels = image_info.get('labels', [])
                
                # Create label file content in YOLO format
                yolo_labels = []
                for label in labels:
                    yolo_line = f"{label.class_id} {label.x_center} {label.y_center} {label.width} {label.height}"
                    yolo_labels.append(yolo_line)
                
                # Upload label file
                label_content = '\n'.join(yolo_labels)
                label_name = f"{os.path.splitext(image_name)[0]}.txt"
                label_path = f"{base_path}/{split_name}/labels/{label_name}"
                
                self._upload_text_file(label_path, label_content)
        
        # Create dataset configuration file
        dataset_config = {
            'path': f'./datasets/{base_path}',
            'train': f'{base_path}/train/images',
            'val': f'{base_path}/validation/images',  
            'test': f'{base_path}/test/images',
            'names': self.class_names
        }
        
        config_content = f"# Dataset configuration for YOLOv8/v11\n"
        config_content += f"# Generated on {datetime.now().isoformat()}\n\n"
        
        for key, value in dataset_config.items():
            if key == 'names':
                config_content += f"{key}:\n"
                for class_id, class_name in value.items():
                    config_content += f"  {class_id}: '{class_name}'\n"
            else:
                config_content += f"{key}: '{value}'\n"
        
        config_path = f"{base_path}/dataset.yaml"
        self._upload_text_file(config_path, config_content)
        
        self.logger.info(f"YOLO format export completed: {base_path}")
        return base_path
    
    def export_coco_format(self, splits: Dict[SplitType, List[Dict]], dataset_version: str) -> str:
        """Export in COCO format"""
        
        self.logger.info("Exporting dataset in COCO format")
        
        base_path = f"coco_v{dataset_version}"
        
        for split_type, images in splits.items():
            split_name = split_type.value
            
            # Build COCO annotation structure
            coco_data = {
                "info": {
                    "year": datetime.now().year,
                    "version": dataset_version,
                    "description": f"Defect detection dataset - {split_name} split",
                    "date_created": datetime.now().isoformat()
                },
                "categories": [
                    {"id": class_id, "name": class_name, "supercategory": "defect"}
                    for class_id, class_name in self.class_names.items()
                ],
                "images": [],
                "annotations": []
            }
            
            annotation_id = 1
            
            for image_id, image_info in enumerate(images, 1):
                image_name = image_info['name']
                width = image_info.get('width', 640)  # Default if not available
                height = image_info.get('height', 640)
                
                # Add image info
                coco_data["images"].append({
                    "id": image_id,
                    "file_name": image_name,
                    "width": width,
                    "height": height
                })
                
                # Add annotations for this image
                labels = image_info.get('labels', [])
                for label in labels:
                    # Convert YOLO format to COCO bbox format (x, y, width, height in pixels)
                    bbox_x = (label.x_center - label.width / 2) * width
                    bbox_y = (label.y_center - label.height / 2) * height
                    bbox_width = label.width * width
                    bbox_height = label.height * height
                    
                    coco_data["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": label.class_id,
                        "bbox": [bbox_x, bbox_y, bbox_width, bbox_height],
                        "area": bbox_width * bbox_height,
                        "iscrowd": 0
                    })
                    
                    annotation_id += 1
            
            # Save COCO annotation file
            annotations_path = f"{base_path}/annotations/{split_name}.json"
            annotations_content = json.dumps(coco_data, indent=2)
            self._upload_text_file(annotations_path, annotations_content)
        
        self.logger.info(f"COCO format export completed: {base_path}")
        return base_path
    
    def export_metadata(self, metadata: DatasetMetadata, export_paths: List[str]) -> str:
        """Export dataset metadata"""
        
        metadata_dict = {
            "version": metadata.version,
            "created_at": metadata.created_at,
            "total_samples": metadata.total_samples,
            "class_distribution": metadata.class_distribution,
            "image_specs": {
                "target_size": metadata.image_specs.target_size,
                "format": metadata.image_specs.format,
                "normalization": metadata.image_specs.normalization
            },
            "augmentations_applied": metadata.augmentations_applied,
            "split_ratios": {
                "train": metadata.split_ratios.train_ratio,
                "validation": metadata.split_ratios.validation_ratio,
                "test": metadata.split_ratios.test_ratio
            },
            "export_formats": export_paths,
            "class_names": self.class_names
        }
        
        metadata_content = json.dumps(metadata_dict, indent=2)
        metadata_path = f"metadata_v{metadata.version}.json"
        
        self._upload_text_file(metadata_path, metadata_content)
        
        self.logger.info(f"Metadata exported: {metadata_path}")
        return metadata_path
    
    def _upload_text_file(self, file_path: str, content: str):
        """Upload text content to blob storage"""
        try:
            blob_client = self.blob_client.get_blob_client(
                container=self.gold_container,
                blob=file_path
            )
            
            blob_client.upload_blob(
                content.encode('utf-8'),
                overwrite=True,
                content_settings={'content_type': 'text/plain'}
            )
            
        except Exception as e:
            self.logger.error(f"Failed to upload {file_path}: {str(e)}")
            raise