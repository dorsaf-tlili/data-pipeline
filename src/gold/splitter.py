import random
from typing import List, Dict, Tuple
from collections import Counter
from ..common.logger import setup_logger
from .models import DataSplit, SplitType, ProcessedImage

class DataSplitter:
    def __init__(self, split_config: DataSplit):
        self.config = split_config
        self.logger = setup_logger(__name__)
        random.seed(self.config.random_seed)
        
    def split_data_stratified(self, image_data: List[Dict]) -> Dict[SplitType, List[Dict]]:
        """Split data maintaining class distribution across splits"""
        
        # Group images by their primary class (most frequent class in image)
        class_groups = self._group_by_primary_class(image_data)
        
        splits = {
            SplitType.TRAIN: [],
            SplitType.VALIDATION: [],
            SplitType.TEST: []
        }
        
        # Split each class group proportionally
        for class_id, images in class_groups.items():
            random.shuffle(images)
            
            train_count = int(len(images) * self.config.train_ratio)
            val_count = int(len(images) * self.config.validation_ratio)
            
            splits[SplitType.TRAIN].extend(images[:train_count])
            splits[SplitType.VALIDATION].extend(images[train_count:train_count + val_count])
            splits[SplitType.TEST].extend(images[train_count + val_count:])
        
        # Log split statistics
        self._log_split_statistics(splits)
        
        return splits
    
    def _group_by_primary_class(self, image_data: List[Dict]) -> Dict[int, List[Dict]]:
        """Group images by their most frequent defect class"""
        class_groups = {}
        
        for image_info in image_data:
            labels = image_info.get('labels', [])
            
            if not labels:
                # Images without labels go to class -1
                primary_class = -1
            else:
                # Find most frequent class in this image
                class_counts = Counter([label.class_id for label in labels])
                primary_class = class_counts.most_common(1)[0][0]
            
            if primary_class not in class_groups:
                class_groups[primary_class] = []
            
            class_groups[primary_class].append(image_info)
        
        return class_groups
    
    def _log_split_statistics(self, splits: Dict[SplitType, List[Dict]]):
        """Log statistics about the data splits"""
        
        total_images = sum(len(images) for images in splits.values())
        
        self.logger.info("Data split statistics:")
        self.logger.info(f"Total images: {total_images}")
        
        for split_type, images in splits.items():
            count = len(images)
            percentage = (count / total_images * 100) if total_images > 0 else 0
            self.logger.info(f"{split_type.value}: {count} images ({percentage:.1f}%)")
            
            # Class distribution within split
            all_labels = []
            for image_info in images:
                all_labels.extend([label.class_id for label in image_info.get('labels', [])])
            
            if all_labels:
                class_dist = Counter(all_labels)
                self.logger.info(f"  Class distribution: {dict(class_dist)}")
    
    def validate_splits(self, splits: Dict[SplitType, List[Dict]]) -> bool:
        """Validate that splits meet minimum requirements"""
        
        # Check all splits have data
        for split_type, images in splits.items():
            if len(images) == 0:
                self.logger.error(f"{split_type.value} split is empty")
                return False
        
        # Check ratios are approximately correct
        total = sum(len(images) for images in splits.values())
        
        actual_train_ratio = len(splits[SplitType.TRAIN]) / total
        actual_val_ratio = len(splits[SplitType.VALIDATION]) / total
        actual_test_ratio = len(splits[SplitType.TEST]) / total
        
        tolerance = 0.05  # 5% tolerance
        
        if abs(actual_train_ratio - self.config.train_ratio) > tolerance:
            self.logger.warning(f"Train ratio deviation: expected {self.config.train_ratio}, got {actual_train_ratio}")
        
        if abs(actual_val_ratio - self.config.validation_ratio) > tolerance:
            self.logger.warning(f"Validation ratio deviation: expected {self.config.validation_ratio}, got {actual_val_ratio}")
        
        if abs(actual_test_ratio - self.config.test_ratio) > tolerance:
            self.logger.warning(f"Test ratio deviation: expected {self.config.test_ratio}, got {actual_test_ratio}")
        
        return True