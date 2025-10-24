from datetime import datetime, timezone
from typing import Optional, Dict, Any
from sqlalchemy import text
from sqlalchemy.engine import Engine
from ..common.logger import setup_logger

class ProcessingStateManager:
    """Manages processing state and checkpoints for incremental data processing"""
    
    def __init__(self, sql_engine: Engine):
        self.sql_engine = sql_engine
        self.logger = setup_logger(__name__)
        self.setup_state_table()
    
    def setup_state_table(self):
        """Create processing_state table if it doesn't exist"""
        
        create_table_query = text("""
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='processing_state' AND xtype='U')
            CREATE TABLE processing_state (
                layer_name NVARCHAR(50) PRIMARY KEY,
                last_processed_timestamp DATETIME2,
                last_processed_file NVARCHAR(500),
                files_processed_count INT DEFAULT 0,
                last_run_status NVARCHAR(20) DEFAULT 'pending',
                created_at DATETIME2 DEFAULT GETDATE(),
                updated_at DATETIME2 DEFAULT GETDATE()
            )
        """)
        
        with self.sql_engine.connect() as conn:
            conn.execute(create_table_query)
            conn.commit()
            
        self.logger.info("Processing state table initialized")
    
    def get_last_processed_timestamp(self, layer_name: str) -> Optional[datetime]:
        """Get the last processed timestamp for a layer"""
        
        query = text("""
            SELECT last_processed_timestamp 
            FROM processing_state 
            WHERE layer_name = :layer_name
        """)
        
        with self.sql_engine.connect() as conn:
            result = conn.execute(query, {'layer_name': layer_name}).fetchone()
            
        if result and result[0]:
            return result[0].replace(tzinfo=timezone.utc)
        
        # Return epoch time for first run (process all files)
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    
    def update_processing_state(self, layer_name: str, timestamp: datetime, 
                               last_file: str = None, files_count: int = 0, 
                               status: str = 'completed'):
        """Update processing state after successful processing"""
        
        # Convert to UTC if timezone-aware
        if timestamp.tzinfo:
            timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)
        
        upsert_query = text("""
            MERGE processing_state AS target
            USING (SELECT :layer_name as layer_name) AS source
            ON target.layer_name = source.layer_name
            WHEN MATCHED THEN
                UPDATE SET 
                    last_processed_timestamp = :timestamp,
                    last_processed_file = :last_file,
                    files_processed_count = files_processed_count + :files_count,
                    last_run_status = :status,
                    updated_at = GETDATE()
            WHEN NOT MATCHED THEN
                INSERT (layer_name, last_processed_timestamp, last_processed_file, 
                       files_processed_count, last_run_status)
                VALUES (:layer_name, :timestamp, :last_file, :files_count, :status);
        """)
        
        with self.sql_engine.connect() as conn:
            conn.execute(upsert_query, {
                'layer_name': layer_name,
                'timestamp': timestamp,
                'last_file': last_file,
                'files_count': files_count,
                'status': status
            })
            conn.commit()
            
        self.logger.info(f"Updated processing state for {layer_name}: {files_count} files processed")
    
    def get_processing_stats(self, layer_name: str) -> Dict[str, Any]:
        """Get comprehensive processing statistics for a layer"""
        
        query = text("""
            SELECT 
                layer_name,
                last_processed_timestamp,
                last_processed_file,
                files_processed_count,
                last_run_status,
                created_at,
                updated_at
            FROM processing_state 
            WHERE layer_name = :layer_name
        """)
        
        with self.sql_engine.connect() as conn:
            result = conn.execute(query, {'layer_name': layer_name}).fetchone()
            
        if result:
            return {
                'layer_name': result[0],
                'last_processed_timestamp': result[1],
                'last_processed_file': result[2],
                'files_processed_count': result[3],
                'last_run_status': result[4],
                'created_at': result[5],
                'updated_at': result[6]
            }
        
        return {}
    
    def mark_processing_failed(self, layer_name: str, error_message: str = None):
        """Mark processing as failed for error recovery"""
        
        update_query = text("""
            UPDATE processing_state 
            SET last_run_status = 'failed',
                updated_at = GETDATE()
            WHERE layer_name = :layer_name
        """)
        
        with self.sql_engine.connect() as conn:
            conn.execute(update_query, {'layer_name': layer_name})
            conn.commit()
            
        self.logger.error(f"Marked {layer_name} processing as failed: {error_message}")
    
    def reset_layer_state(self, layer_name: str):
        """Reset processing state for a layer (forces full reprocessing)"""
        
        delete_query = text("""
            DELETE FROM processing_state WHERE layer_name = :layer_name
        """)
        
        with self.sql_engine.connect() as conn:
            conn.execute(delete_query, {'layer_name': layer_name})
            conn.commit()
            
        self.logger.info(f"Reset processing state for {layer_name} - next run will be full processing")