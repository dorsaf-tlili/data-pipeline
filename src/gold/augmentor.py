import cv2
import numpy as np
from PIL import Image, ImageEnhance
import random
from typing import Tuple, List
from ..common.logger import setup_logger
from .models import AugmentationConfig
from ..common.models import BoundingBox

class DataAugmentor:
    def __init__(self, config: AugmentationConfig):
        self.config = config
        self.logger = setup_logger(__name__)
        
    def augment_image_and_labels(self, image: np.ndarray, bboxes: List[BoundingBox]) -> Tuple[np.ndarray, List[BoundingBox]]:
        """Apply random augmentations to image and adjust bounding boxes accordingly"""
        
        augmented_image = image.copy()
        augmented_bboxes = [bbox for bbox in bboxes]  # Create copies
        
        # Convert to PIL for some operations
        pil_image = Image.fromarray(cv2.cvtColor(augmented_image, cv2.COLOR_BGR2RGB))
        
        # Brightness adjustment
        if random.random() < 0.5:
            brightness_factor = random.uniform(*self.config.brightness_range)
            enhancer = ImageEnhance.Brightness(pil_image)
            pil_image = enhancer.enhance(brightness_factor)
        
        # Contrast adjustment
        if random.random() < 0.5:
            contrast_factor = random.uniform(*self.config.contrast_range)
            enhancer = ImageEnhance.Contrast(pil_image)
            pil_image = enhancer.enhance(contrast_factor)
        
        # Convert back to numpy
        augmented_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Horizontal flip
        if self.config.horizontal_flip and random.random() < 0.5:
            augmented_image = cv2.flip(augmented_image, 1)
            augmented_bboxes = self._flip_bboxes_horizontal(augmented_bboxes)
        
        # Rotation
        if random.random() < 0.3:
            angle = random.uniform(-self.config.rotation_range, self.config.rotation_range)
            augmented_image, augmented_bboxes = self._rotate_image_and_bboxes(
                augmented_image, augmented_bboxes, angle
            )
        
        # Add noise
        if random.random() < 0.3:
            augmented_image = self._add_noise(augmented_image)
        
        return augmented_image, augmented_bboxes
    
    def _flip_bboxes_horizontal(self, bboxes: List[BoundingBox]) -> List[BoundingBox]:
        """Flip bounding boxes horizontally (YOLO format)"""
        flipped_bboxes = []
        for bbox in bboxes:
            # In YOLO format, x_center becomes (1.0 - x_center) for horizontal flip
            flipped_bbox = BoundingBox(
                class_id=bbox.class_id,
                x_center=1.0 - bbox.x_center,
                y_center=bbox.y_center,
                width=bbox.width,
                height=bbox.height
            )
            flipped_bboxes.append(flipped_bbox)
        return flipped_bboxes
    
    def _rotate_image_and_bboxes(self, image: np.ndarray, bboxes: List[BoundingBox], 
                                angle: float) -> Tuple[np.ndarray, List[BoundingBox]]:
        """Rotate image and adjust bounding boxes"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Rotate image
        rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))
        
        # For small rotations, keep bboxes as-is (simplification)
        # For production, you'd want proper bbox transformation
        return rotated_image, bboxes
    
    def _add_noise(self, image: np.ndarray) -> np.ndarray:
        """Add Gaussian noise to image"""
        noise = np.random.normal(0, self.config.noise_factor * 255, image.shape)
        noisy_image = np.clip(image + noise, 0, 255).astype(np.uint8)
        return noisy_image
    
    def resize_image_and_labels(self, image: np.ndarray, bboxes: List[BoundingBox], 
                               target_size: Tuple[int, int]) -> Tuple[np.ndarray, List[BoundingBox]]:
        """Resize image and keep YOLO labels (normalized coordinates remain valid)"""
        resized_image = cv2.resize(image, target_size)
        # YOLO coordinates are normalized, so no adjustment needed for resize
        return resized_image, bboxes