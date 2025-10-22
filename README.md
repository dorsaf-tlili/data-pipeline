# Azure Data Pipeline

A multi-layer data pipeline for processing images and labels from Azure Data Lake.

## Architecture

- **Bronze Layer**: Copies raw images and labels from Data Lake to separate containers
- **Silver Layer**: Processes images/labels and stores metadata in SQL tables
- **Gold Layer**: Creates ML-ready datasets with augmentation, splitting, and format conversion

## Setup

1. Update `config/config.yaml` with your Azure resources
2. Build and run with Docker:

```bash
# Build the image
docker build -t data-pipeline .

# Run bronze layer only
docker run --env-file .env data-pipeline python main.py bronze

# Run silver layer only  
docker run --env-file .env data-pipeline python main.py silver

# Run gold layer only
docker run --env-file .env data-pipeline python main.py gold

# Run all layers
docker run --env-file .env data-pipeline python main.py all
```

## Configuration

### Environment Variables (Security Credentials)
Copy `.env.example` to `.env` and fill in your Azure credentials:
```bash
cp .env.example .env
```

Edit `.env` with your Azure authentication details:
- `AZURE_CLIENT_ID`: Your Azure Service Principal Client ID
- `AZURE_CLIENT_SECRET`: Your Azure Service Principal Secret
- `AZURE_TENANT_ID`: Your Azure Tenant ID

### Application Configuration
Update `config/config.yaml` with your Azure resource names:
- `storage.account_name`: Azure Storage Account name
- `sql.server_name`: Azure SQL Server name
- `sql.database_name`: Database name
- `class_names`: YOLO class mappings for your dataset

## Database Schema

### Images Table
- id, name, url, size, width, height, created_at

### Labels Table  
- id, image_id, class_id, class_name, x_center, y_center, width, height, created_at