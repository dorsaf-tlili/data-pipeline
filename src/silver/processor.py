import os
import uuid
from typing import List, Dict, Optional
from PIL import Image
from io import BytesIO
from azure.storage.blob import BlobClient
from sqlalchemy import text
from ..common.logger import setup_logger
from ..common.azure_client import AzureClientManager
from ..common.models import ImageMetadata, LabelMetadata, BoundingBox

class SilverProcessor:
    def __init__(self, storage_account: str, images_container: str, labels_container: str,
                 sql_server: str, sql_database: str, class_names: Dict[int, str]):
        self.logger = setup_logger(__name__)
        self.azure_client = AzureClientManager()
        self.storage_account = storage_account
        self.images_container = images_container
        self.labels_container = labels_container
        self.blob_client = self.azure_client.get_blob_client(storage_account)
        self.sql_engine = self.azure_client.get_sql_engine(sql_server, sql_database)
        self.class_names = class_names
        
    def setup_sql_tables(self):
        create_images_table = """
        IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='images' AND xtype='U')
        CREATE TABLE images (
            id NVARCHAR(50) PRIMARY KEY,
            name NVARCHAR(255) NOT NULL,
            url NVARCHAR(500) NOT NULL,
            size BIGINT NOT NULL,
            width INT,
            height INT,
            created_at DATETIME2 DEFAULT GETDATE()
        )
        """
        
        create_labels_table = """
        IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='labels' AND xtype='U')
        CREATE TABLE labels (
            id NVARCHAR(50) PRIMARY KEY,
            image_id NVARCHAR(50) NOT NULL,
            class_id INT NOT NULL,
            class_name NVARCHAR(100) NOT NULL,
            x_center FLOAT NOT NULL,
            y_center FLOAT NOT NULL,
            width FLOAT NOT NULL,
            height FLOAT NOT NULL,
            created_at DATETIME2 DEFAULT GETDATE(),
            FOREIGN KEY (image_id) REFERENCES images(id)
        )
        """
        
        with self.sql_engine.connect() as conn:
            conn.execute(text(create_images_table))
            conn.execute(text(create_labels_table))
            conn.commit()
            
        self.logger.info("SQL tables created successfully")
    
    def parse_yolo_labels(self, label_content: str) -> List[BoundingBox]:
        bboxes = []
        lines = label_content.strip().split('\n')
        
        for line in lines:
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 5:
                    bbox = BoundingBox(
                        class_id=int(parts[0]),
                        x_center=float(parts[1]),
                        y_center=float(parts[2]),
                        width=float(parts[3]),
                        height=float(parts[4])
                    )
                    bboxes.append(bbox)
                    
        return bboxes
    
    def get_image_dimensions(self, blob_data: bytes) -> tuple[Optional[int], Optional[int]]:
        try:
            with Image.open(BytesIO(blob_data)) as img:
                return img.width, img.height
        except Exception as e:
            self.logger.warning(f"Could not get image dimensions: {str(e)}")
            return None, None
    
    def process_images_and_labels(self) -> int:
        processed_count = 0
        
        try:
            container_client = self.blob_client.get_container_client(self.images_container)
            image_blobs = container_client.list_blobs()
            
            for image_blob in image_blobs:
                try:
                    image_name = image_blob.name
                    base_name = os.path.splitext(image_name)[0]
                    label_name = f"{base_name}.txt"
                    
                    image_blob_client = self.blob_client.get_blob_client(
                        container=self.images_container,
                        blob=image_name
                    )
                    
                    image_data = image_blob_client.download_blob().readall()
                    image_size = len(image_data)
                    width, height = self.get_image_dimensions(image_data)
                    
                    image_url = image_blob_client.url
                    image_id = str(uuid.uuid4())
                    
                    image_metadata = ImageMetadata(
                        id=image_id,
                        name=image_name,
                        url=image_url,
                        size=image_size,
                        width=width,
                        height=height
                    )
                    
                    self._insert_image_metadata(image_metadata)
                    
                    try:
                        label_blob_client = self.blob_client.get_blob_client(
                            container=self.labels_container,
                            blob=label_name
                        )
                        
                        label_content = label_blob_client.download_blob().readall().decode('utf-8')
                        bboxes = self.parse_yolo_labels(label_content)
                        
                        for bbox in bboxes:
                            label_id = str(uuid.uuid4())
                            class_name = self.class_names.get(bbox.class_id, f"class_{bbox.class_id}")
                            
                            label_metadata = LabelMetadata(
                                id=label_id,
                                image_id=image_id,
                                class_id=bbox.class_id,
                                class_name=class_name,
                                x_center=bbox.x_center,
                                y_center=bbox.y_center,
                                width=bbox.width,
                                height=bbox.height
                            )
                            
                            self._insert_label_metadata(label_metadata)
                            
                    except Exception as e:
                        self.logger.warning(f"No label file found for {image_name}: {str(e)}")
                    
                    processed_count += 1
                    
                    if processed_count % 50 == 0:
                        self.logger.info(f"Processed {processed_count} images")
                        
                except Exception as e:
                    self.logger.error(f"Error processing {image_name}: {str(e)}")
                    
        except Exception as e:
            self.logger.error(f"Error processing images: {str(e)}")
            raise
            
        self.logger.info(f"Silver layer processing completed. Processed {processed_count} images")
        return processed_count
    
    def _insert_image_metadata(self, image: ImageMetadata):
        insert_query = text("""
            INSERT INTO images (id, name, url, size, width, height)
            VALUES (:id, :name, :url, :size, :width, :height)
        """)
        
        with self.sql_engine.connect() as conn:
            conn.execute(insert_query, {
                'id': image.id,
                'name': image.name,
                'url': image.url,
                'size': image.size,
                'width': image.width,
                'height': image.height
            })
            conn.commit()
    
    def _insert_label_metadata(self, label: LabelMetadata):
        insert_query = text("""
            INSERT INTO labels (id, image_id, class_id, class_name, x_center, y_center, width, height)
            VALUES (:id, :image_id, :class_id, :class_name, :x_center, :y_center, :width, :height)
        """)
        
        with self.sql_engine.connect() as conn:
            conn.execute(insert_query, {
                'id': label.id,
                'image_id': label.image_id,
                'class_id': label.class_id,
                'class_name': label.class_name,
                'x_center': label.x_center,
                'y_center': label.y_center,
                'width': label.width,
                'height': label.height
            })
            conn.commit()