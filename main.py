#!/usr/bin/env python3

import sys
import os
import argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.common.config import ConfigManager
from src.common.logger import setup_logger
from src.bronze.processor import BronzeProcessor
from src.silver.processor import SilverProcessor
from src.gold.processor import GoldProcessor

def run_bronze_layer(incremental: bool = True):
    logger = setup_logger("bronze_pipeline")
    config = ConfigManager()
    
    storage_config = config.get_storage_config()
    sql_config = config.get_sql_config()
    
    # Initialize processor with SQL connection for state management
    processor = BronzeProcessor(
        storage_account=storage_config['account_name'],
        images_container=storage_config['images_container'],
        labels_container=storage_config['labels_container'],
        sql_server=sql_config['server_name'],
        sql_database=sql_config['database_name']
    )
    
    logger.info("Setting up containers")
    processor.setup_containers()
    
    mode_text = "incremental" if incremental else "full"
    logger.info(f"Processing data lake files ({mode_text} mode)")
    count = processor.process_data_lake_files(storage_config['data_lake_path'], incremental=incremental)
    
    logger.info(f"Bronze layer completed: {count} files processed")
    return count

def run_silver_layer():
    logger = setup_logger("silver_pipeline")
    config = ConfigManager()
    
    storage_config = config.get_storage_config()
    sql_config = config.get_sql_config()
    class_names = config.get_class_names()
    
    processor = SilverProcessor(
        storage_account=storage_config['account_name'],
        images_container=storage_config['images_container'],
        labels_container=storage_config['labels_container'],
        sql_server=sql_config['server_name'],
        sql_database=sql_config['database_name'],
        class_names=class_names
    )
    
    logger.info("Setting up SQL tables")
    processor.setup_sql_tables()
    
    logger.info("Processing images and labels")
    count = processor.process_images_and_labels()
    
    logger.info(f"Silver layer completed: {count} images processed")
    return count

def run_gold_layer():
    logger = setup_logger("gold_pipeline")
    config = ConfigManager()
    
    storage_config = config.get_storage_config()
    sql_config = config.get_sql_config()
    gold_config = config.config.get('gold', {})
    class_names = config.get_class_names()
    
    processor = GoldProcessor(
        storage_account=storage_config['account_name'],
        images_container=storage_config['images_container'],
        labels_container=storage_config['labels_container'],
        gold_container=gold_config.get('container', 'gold-datasets'),
        sql_server=sql_config['server_name'],
        sql_database=sql_config['database_name'],
        class_names=class_names,
        gold_config=gold_config
    )
    
    logger.info("Processing data for ML training")
    metadata_path = processor.process_to_gold_layer()
    
    logger.info(f"Gold layer completed: {metadata_path}")
    return metadata_path

def show_processing_stats():
    """Display processing statistics for all layers"""
    config = ConfigManager()
    sql_config = config.get_sql_config()
    
    try:
        from src.common.azure_client import AzureClientManager
        from src.common.state_manager import ProcessingStateManager
        
        azure_client = AzureClientManager()
        sql_engine = azure_client.get_sql_engine(sql_config['server_name'], sql_config['database_name'])
        state_manager = ProcessingStateManager(sql_engine)
        
        layers = ['bronze', 'silver', 'gold']
        
        print("\n=== Processing Statistics ===")
        for layer in layers:
            stats = state_manager.get_processing_stats(layer)
            if stats:
                print(f"\n{layer.upper()} Layer:")
                print(f"  Last processed: {stats.get('last_processed_timestamp', 'Never')}")
                print(f"  Files processed: {stats.get('files_processed_count', 0)}")
                print(f"  Last status: {stats.get('last_run_status', 'Unknown')}")
                print(f"  Last file: {stats.get('last_processed_file', 'None')}")
            else:
                print(f"\n{layer.upper()} Layer: No processing history")
        print()
        
    except Exception as e:
        print(f"Error retrieving stats: {str(e)}")

def reset_layer_state(layer_name: str):
    """Reset processing state for a specific layer"""
    config = ConfigManager()
    sql_config = config.get_sql_config()
    
    try:
        from src.common.azure_client import AzureClientManager
        from src.common.state_manager import ProcessingStateManager
        
        azure_client = AzureClientManager()
        sql_engine = azure_client.get_sql_engine(sql_config['server_name'], sql_config['database_name'])
        state_manager = ProcessingStateManager(sql_engine)
        
        state_manager.reset_layer_state(layer_name)
        print(f"Reset processing state for {layer_name} layer")
        
    except Exception as e:
        print(f"Error resetting state: {str(e)}")

def main():
    parser = argparse.ArgumentParser(description='Azure Data Pipeline Processor')
    parser.add_argument('layer', choices=['bronze', 'silver', 'gold', 'all'],
                       help='Which layer to process')
    parser.add_argument('--full', action='store_true',
                       help='Force full processing (ignore incremental state)')
    parser.add_argument('--reset-state', metavar='LAYER',
                       help='Reset processing state for specified layer')
    parser.add_argument('--show-stats', action='store_true',
                       help='Show processing statistics and exit')
    
    args = parser.parse_args()
    
    # Handle special commands
    if args.show_stats:
        show_processing_stats()
        return
        
    if args.reset_state:
        reset_layer_state(args.reset_state)
        return
    
    # Determine processing mode
    incremental = not args.full
    
    try:
        if args.layer == "bronze":
            run_bronze_layer(incremental=incremental)
        elif args.layer == "silver":
            run_silver_layer()
        elif args.layer == "gold":
            run_gold_layer()
        elif args.layer == "all":
            run_bronze_layer(incremental=incremental)
            run_silver_layer()
            run_gold_layer()
            
    except Exception as e:
        print(f"Pipeline execution failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()