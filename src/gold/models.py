from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from enum import Enum
import json

class SplitType(Enum):
    TRAIN = "train"
    VALIDATION = "validation" 
    TEST = "test"

class ExportFormat(Enum):
    YOLO = "yolo"
    COCO = "coco"
    TFRECORD = "tfrecord"
    PYTORCH = "pytorch"

@dataclass
class AugmentationConfig:
    rotation_range: float = 15.0
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    horizontal_flip: bool = True
    vertical_flip: bool = False
    zoom_range: float = 0.1
    noise_factor: float = 0.02

@dataclass
class DataSplit:
    train_ratio: float = 0.7
    validation_ratio: float = 0.2
    test_ratio: float = 0.1
    random_seed: int = 42

@dataclass
class ImageSpecs:
    target_size: Tuple[int, int] = (640, 640)
    format: str = "RGB"
    normalization: str = "imagenet"  # "imagenet" or "custom"
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

@dataclass
class DatasetMetadata:
    version: str
    total_samples: Dict[str, int]
    class_distribution: Dict[str, int]
    image_specs: ImageSpecs
    augmentations_applied: List[str]
    split_ratios: DataSplit
    created_at: str
    
    def to_json(self) -> str:
        return json.dumps(self, default=lambda o: o.__dict__, indent=2)

@dataclass
class QualityMetrics:
    id: str
    total_images: int
    valid_images: int
    corrupted_images: int
    class_distribution: Dict[str, int]
    avg_image_size: float
    dataset_version: str
    issues_found: List[str]

@dataclass
class ProcessedImage:
    original_id: str
    processed_id: str
    split_type: SplitType
    augmentation_applied: List[str]
    file_path: str
    label_path: str