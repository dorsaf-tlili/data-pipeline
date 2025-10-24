import os
from datetime import datetime, timezone
from typing import List, Tuple, Optional
from azure.storage.blob import BlobServiceClient, BlobClient
from azure.storage.filedatalake import DataLakeServiceClient
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from ..common.logger import setup_logger
from ..common.azure_client import AzureClientManager
from ..common.state_manager import ProcessingStateManager

class BronzeProcessor:
    def __init__(self, storage_account: str, images_container: str, labels_container: str,
                 sql_server: str = None, sql_database: str = None):
        self.logger = setup_logger(__name__)
        self.azure_client = AzureClientManager()
        self.storage_account = storage_account
        self.images_container = images_container
        self.labels_container = labels_container
        self.blob_client = self.azure_client.get_blob_client(storage_account)
        
        # Initialize state manager if SQL connection provided
        self.state_manager = None
        if sql_server and sql_database:
            sql_engine = self.azure_client.get_sql_engine(sql_server, sql_database)
            self.state_manager = ProcessingStateManager(sql_engine)
        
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
    
    def process_data_lake_files(self, data_lake_path: str, incremental: bool = True) -> int:
        """Process files from data lake with optional incremental processing"""
        
        if incremental and self.state_manager:
            return self._process_incremental(data_lake_path)
        else:
            return self._process_full(data_lake_path)
    
    def _process_incremental(self, data_lake_path: str) -> int:
        """Process only files modified since last run"""
        
        # Get last processed timestamp
        last_processed = self.state_manager.get_last_processed_timestamp('bronze')
        self.logger.info(f"Processing files modified after: {last_processed}")
        
        processed_count = 0
        latest_timestamp = last_processed
        
        try:
            # Get files modified since last processing
            new_files = self._get_modified_files_since(data_lake_path, last_processed)
            
            if not new_files:
                self.logger.info("No new files to process")
                return 0
            
            self.logger.info(f"Found {len(new_files)} new/modified files")
            
            # Process new files and track latest timestamp
            processed_count, latest_timestamp = self._process_file_batch(new_files)
            
            # Update processing state
            if processed_count > 0:
                self.state_manager.update_processing_state(
                    'bronze', 
                    latest_timestamp,
                    new_files[-1]['name'] if new_files else None,
                    processed_count
                )
            
        except Exception as e:
            self.logger.error(f"Error in incremental processing: {str(e)}")
            if self.state_manager:
                self.state_manager.mark_processing_failed('bronze', str(e))
            raise
        
        return processed_count
    
    def _process_full(self, data_lake_path: str) -> int:
        """Process all files in data lake (original behavior)"""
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
    
    def _get_modified_files_since(self, data_lake_path: str, since_timestamp: datetime) -> List[dict]:
        """Get files modified since the given timestamp"""
        
        datalake_client = DataLakeServiceClient(
            account_url=f"https://{self.storage_account}.dfs.core.windows.net",
            credential=self.azure_client.credential
        )
        
        modified_files = []
        
        try:
            filesystem = datalake_client.get_file_system_client("datalake")
            paths = filesystem.get_paths(path=data_lake_path, recursive=True)
            
            for path in paths:
                if not path.is_directory:
                    # Get file properties to check modification time
                    try:
                        file_client = filesystem.get_file_client(path.name)
                        file_props = file_client.get_file_properties()
                        
                        # Convert to UTC for comparison
                        file_modified = file_props.last_modified
                        if file_modified.tzinfo is None:
                            file_modified = file_modified.replace(tzinfo=timezone.utc)
                        
                        # Only include files modified after last processed timestamp
                        if file_modified > since_timestamp:
                            if path.name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.txt')):
                                modified_files.append({
                                    'name': path.name,
                                    'path': path.name,
                                    'last_modified': file_modified,
                                    'size': file_props.size
                                })
                                
                    except Exception as e:
                        self.logger.warning(f"Could not get properties for {path.name}: {str(e)}")
                        continue
            
            # Sort by modification time to process oldest first
            modified_files.sort(key=lambda x: x['last_modified'])
            
        except Exception as e:
            self.logger.error(f"Error getting modified files: {str(e)}")
            raise
            
        return modified_files
    
    def _process_file_batch(self, files: List[dict]) -> Tuple[int, datetime]:
        """Process a batch of files and return count and latest timestamp"""
        
        datalake_client = DataLakeServiceClient(
            account_url=f"https://{self.storage_account}.dfs.core.windows.net",
            credential=self.azure_client.credential
        )
        
        processed_count = 0
        latest_timestamp = datetime(1970, 1, 1, tzinfo=timezone.utc)
        
        try:
            filesystem = datalake_client.get_file_system_client("datalake")
            
            # Separate images and labels for efficient processing
            image_files = [f for f in files if f['name'].lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            label_files = [f for f in files if f['name'].lower().endswith('.txt')]
            
            self.logger.info(f"Processing {len(image_files)} images and {len(label_files)} labels")
            
            for image_file in image_files:
                try:
                    # Process image
                    file_client = filesystem.get_file_client(image_file['path'])
                    file_data = file_client.download_file()
                    
                    image_name = os.path.basename(image_file['name'])
                    blob_client = self.blob_client.get_blob_client(
                        container=self.images_container,
                        blob=image_name
                    )
                    
                    blob_client.upload_blob(
                        file_data.readall(),
                        overwrite=True,
                        content_settings={'content_type': 'image/jpeg'}
                    )
                    
                    # Look for corresponding label file
                    base_name = os.path.splitext(image_name)[0]
                    label_name = f"{base_name}.txt"
                    label_path = os.path.join(os.path.dirname(image_file['path']), label_name)
                    
                    # Check if label exists in our modified files list
                    matching_label = next((lf for lf in label_files if lf['path'] == label_path), None)
                    
                    if matching_label:
                        try:
                            label_file_client = filesystem.get_file_client(matching_label['path'])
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
                            
                        except Exception as e:
                            self.logger.warning(f"Error processing label {label_path}: {str(e)}")
                    
                    processed_count += 1
                    
                    # Track latest timestamp
                    if image_file['last_modified'] > latest_timestamp:
                        latest_timestamp = image_file['last_modified']
                    
                    if processed_count % 50 == 0:
                        self.logger.info(f"Processed {processed_count} files")
                        
                except Exception as e:
                    self.logger.error(f"Error processing {image_file['name']}: {str(e)}")
                    continue
                    
        except Exception as e:
            self.logger.error(f"Error processing file batch: {str(e)}")
            raise
            
        return processed_count, latest_timestamp