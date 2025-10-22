#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.common.config import ConfigManager
from src.common.logger import setup_logger
from src.bronze.processor import BronzeProcessor
from src.silver.processor import SilverProcessor
from src.gold.processor import GoldProcessor

def run_bronze_layer():
    logger = setup_logger("bronze_pipeline")
    config = ConfigManager()
    
    storage_config = config.get_storage_config()
    
    processor = BronzeProcessor(
        storage_account=storage_config['account_name'],
        images_container=storage_config['images_container'],
        labels_container=storage_config['labels_container']
    )
    
    logger.info("Setting up containers")
    processor.setup_containers()
    
    logger.info("Processing data lake files")
    count = processor.process_data_lake_files(storage_config['data_lake_path'])
    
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

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py [bronze|silver|gold|all]")
        sys.exit(1)
    
    mode = sys.argv[1].lower()
    
    if mode == "bronze":
        run_bronze_layer()
    elif mode == "silver":
        run_silver_layer()
    elif mode == "gold":
        run_gold_layer()
    elif mode == "all":
        run_bronze_layer()
        run_silver_layer()
        run_gold_layer()
    else:
        print("Invalid mode. Use 'bronze', 'silver', 'gold', or 'all'")
        sys.exit(1)

if __name__ == "__main__":
    main()