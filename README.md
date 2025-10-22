# Azure Data Pipeline

A multi-layer data pipeline for processing images and labels from Azure Data Lake.

## Architecture

- **Bronze Layer**: Copies raw images and labels from Data Lake to separate containers
- **Silver Layer**: Processes images/labels and stores metadata in SQL tables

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

# Run both layers
docker run --env-file .env data-pipeline python main.py both
```

## Configuration

Update `config/config.yaml`:
- `storage.account_name`: Azure Storage Account name
- `sql.server_name`: Azure SQL Server name
- `sql.database_name`: Database name
- `class_names`: YOLO class mappings

## Environment Variables

Create `.env` file:
```
AZURE_CLIENT_ID=your-client-id
AZURE_CLIENT_SECRET=your-client-secret
AZURE_TENANT_ID=your-tenant-id
```

## Database Schema

### Images Table
- id, name, url, size, width, height, created_at

### Labels Table  
- id, image_id, class_id, class_name, x_center, y_center, width, height, created_at