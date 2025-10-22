import yaml
import os
from typing import Dict, Any

class ConfigManager:
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
        
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
    
    def get_storage_config(self) -> Dict[str, str]:
        return self.config['storage']
    
    def get_sql_config(self) -> Dict[str, str]:
        return self.config['sql']
    
    def get_class_names(self) -> Dict[int, str]:
        return self.config['class_names']
    
    def get_logging_level(self) -> str:
        return self.config.get('logging', {}).get('level', 'INFO')