import os
from typing import Optional
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
import pyodbc
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

class AzureClientManager:
    def __init__(self):
        self.credential = DefaultAzureCredential()
        self._blob_client = None
        self._sql_engine = None
    
    def get_blob_client(self, account_name: str) -> BlobServiceClient:
        if not self._blob_client:
            account_url = f"https://{account_name}.blob.core.windows.net"
            self._blob_client = BlobServiceClient(
                account_url=account_url,
                credential=self.credential
            )
        return self._blob_client
    
    def get_sql_engine(self, server_name: str, database_name: str) -> Engine:
        if not self._sql_engine:
            connection_string = (
                f"mssql+pyodbc://@{server_name}.database.windows.net/{database_name}"
                f"?driver=ODBC+Driver+18+for+SQL+Server&authentication=ActiveDirectoryDefault"
            )
            self._sql_engine = create_engine(connection_string)
        return self._sql_engine