import os
from typing import List, Tuple
from azure.storage.blob import BlobServiceClient, BlobClient
from azure.storage.filedatalake import DataLakeServiceClient
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from ..common.logger import setup_logger
from ..common.azure_client import AzureClientManager

class BronzeProcessor:
    def __init__(self, storage_account: str, images_container: str, labels_container: str):
        self.logger = setup_logger(__name__)
        self.azure_client = AzureClientManager()
        self.storage_account = storage_account
        self.images_container = images_container
        self.labels_container = labels_container
        self.blob_client = self.azure_client.get_blob_client(storage_account)
        
    def setup_containers(self):
        try:
            self.blob_client.create_container(self.images_container)
            self.logger.info(f"Created images container: {self.images_container}")
        except ResourceExistsError:
            self.logger.info(f"Images container already exists: {self.images_container}")
            
        try:
            self.blob_client.create_container(self.labels_container)
            self.logger.info(f"Created labels container: {self.labels_container}")
        except ResourceExistsError:
            self.logger.info(f"Labels container already exists: {self.labels_container}")
    
    def process_data_lake_files(self, data_lake_path: str) -> int:
        datalake_client = DataLakeServiceClient(
            account_url=f"https://{self.storage_account}.dfs.core.windows.net",
            credential=self.azure_client.credential
        )
        
        processed_count = 0
        
        try:
            filesystem = datalake_client.get_file_system_client("datalake")
            paths = filesystem.get_paths(path=data_lake_path, recursive=True)
            
            image_files = []
            label_files = []
            
            for path in paths:
                if not path.is_directory:
                    if path.name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        image_files.append(path.name)
                    elif path.name.lower().endswith('.txt'):
                        label_files.append(path.name)
            
            self.logger.info(f"Found {len(image_files)} images and {len(label_files)} labels")
            
            for image_path in image_files:
                try:
                    file_client = filesystem.get_file_client(image_path)
                    file_data = file_client.download_file()
                    
                    image_name = os.path.basename(image_path)
                    blob_client = self.blob_client.get_blob_client(
                        container=self.images_container,
                        blob=image_name
                    )
                    
                    blob_client.upload_blob(
                        file_data.readall(),
                        overwrite=True,
                        content_settings={'content_type': 'image/jpeg'}
                    )
                    
                    base_name = os.path.splitext(image_name)[0]
                    label_name = f"{base_name}.txt"
                    label_path = os.path.join(os.path.dirname(image_path), label_name)
                    
                    if any(label_path in lf for lf in label_files):
                        try:
                            label_file_client = filesystem.get_file_client(label_path)
                            label_data = label_file_client.download_file()
                            
                            label_blob_client = self.blob_client.get_blob_client(
                                container=self.labels_container,
                                blob=label_name
                            )
                            
                            label_blob_client.upload_blob(
                                label_data.readall(),
                                overwrite=True,
                                content_settings={'content_type': 'text/plain'}
                            )
                            
                        except ResourceNotFoundError:
                            self.logger.warning(f"Label file not found: {label_path}")
                    
                    processed_count += 1
                    
                    if processed_count % 100 == 0:
                        self.logger.info(f"Processed {processed_count} files")
                        
                except Exception as e:
                    self.logger.error(f"Error processing {image_path}: {str(e)}")
                    
        except Exception as e:
            self.logger.error(f"Error accessing data lake: {str(e)}")
            raise
            
        self.logger.info(f"Bronze layer processing completed. Processed {processed_count} files")
        return processed_count