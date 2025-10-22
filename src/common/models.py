from dataclasses import dataclass
from typing import List, Optional
import os

@dataclass
class BoundingBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

@dataclass
class ImageMetadata:
    id: Optional[str]
    name: str
    url: str
    size: int
    width: Optional[int] = None
    height: Optional[int] = None

@dataclass
class LabelMetadata:
    id: Optional[str]
    image_id: str
    class_id: int
    class_name: str
    x_center: float
    y_center: float
    width: float
    height: float