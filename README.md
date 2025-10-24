# Azure Data Pipeline for Defect Detection

A comprehensive multi-layer data pipeline that transforms raw image and label data from Azure Data Lake into ML-ready datasets for defect detection model retraining. Built with Azure best practices using managed identity authentication and scalable blob storage.

## Pipeline Architecture

```mermaid
graph TD
    A[Azure Data Lake<br/>Raw Images & Labels] --> B[Bronze Layer]
    B --> C[Silver Layer] 
    C --> D[Gold Layer]
    
    B --> E[Azure Blob Storage<br/>Images Container]
    B --> F[Azure Blob Storage<br/>Labels Container]
    
    C --> G[Azure SQL Database<br/>Images Table]
    C --> H[Azure SQL Database<br/>Labels Table]
    C --> I[Azure SQL Database<br/>Quality Metrics]
    
    D --> J[YOLO Format<br/>dataset.yaml + labels/]
    D --> K[COCO Format<br/>annotations.json]
    D --> L[Dataset Metadata<br/>versions & stats]
    
    style A fill:#e1f5fe
    style B fill:#fff3e0
    style C fill:#f3e5f5
    style D fill:#e8f5e8
    style E fill:#fff3e0
    style F fill:#fff3e0
    style G fill:#f3e5f5
    style H fill:#f3e5f5
    style I fill:#f3e5f5
    style J fill:#e8f5e8
    style K fill:#e8f5e8
    style L fill:#e8f5e8
```

## Layer Details

### 🥉 Bronze Layer (`src/bronze/processor.py`)
**Purpose**: Raw data ingestion and initial storage organization

**What it does:**
- Scans Azure Data Lake for image files (`.jpg`, `.jpeg`, `.png`, `.bmp`)
- Identifies corresponding label files (`.txt` with same filename)  
- Copies images to dedicated `images` container in Azure Blob Storage
- Copies YOLO format labels to dedicated `labels` container
- Handles large-scale data transfers with retry logic and progress tracking
- Uses managed identity for secure Azure authentication

**Key Features:**
- **Incremental Processing**: Only processes files modified since last run
- **State Management**: Tracks processing checkpoints in SQL database  
- **Automatic container creation and management
- **Bulk file processing** with batch operations
- **Error handling** for missing label files
- **Progress logging** every 50 processed files in incremental mode

**Incremental Processing Benefits:**
- ⚡ **Faster runs**: Skip already processed files
- 📊 **State tracking**: Resume from failures automatically  
- 🔄 **Efficient**: Only process new/modified data
- 📈 **Scalable**: Handle growing datasets without performance degradation

### 🥈 Silver Layer (`src/silver/processor.py`)
**Purpose**: Data validation, metadata extraction, and structured storage

**What it does:**
- Processes images from Bronze containers to extract metadata
- Parses YOLO format labels (class_id, x_center, y_center, width, height)
- Extracts image dimensions using PIL
- Stores structured metadata in Azure SQL Database tables
- Creates relationships between images and their multiple labels
- Validates bounding box coordinates and image integrity

**Database Schema:**
```sql
-- Images metadata table
CREATE TABLE images (
    id NVARCHAR(50) PRIMARY KEY,
    name NVARCHAR(255) NOT NULL,
    url NVARCHAR(500) NOT NULL,
    size BIGINT NOT NULL,
    width INT,
    height INT,
    created_at DATETIME2 DEFAULT GETDATE()
);

-- Labels/annotations table  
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
);
```

### 🥇 Gold Layer (`src/gold/processor.py`)
**Purpose**: ML-ready dataset generation with augmentation and format conversion

**What it does:**
- Loads processed data from Silver layer SQL tables
- Performs data quality validation and corruption detection
- Splits data stratified by class (70% train, 20% validation, 10% test)
- Applies data augmentation to training images:
  - Rotation (±15°), brightness/contrast adjustment
  - Horizontal flipping, noise addition
  - Maintains bounding box coordinate accuracy
- Resizes all images to target size (default: 640x640)
- Exports datasets in multiple ML framework formats
- Creates comprehensive dataset metadata and lineage tracking

**Data Augmentation Pipeline:**
```python
# Training data gets augmented (2-3x multiplier)
- Original image → Direct resize
- Augmented v1 → Rotation + brightness + resize  
- Augmented v2 → Flip + contrast + noise + resize

# Validation/Test data gets resized only
- Original image → Direct resize to target size
```

**Export Formats:**
1. **YOLO Format** (`yolo_v1.0.0/`):
   - `dataset.yaml` - Configuration file for YOLOv8/v11
   - `train/labels/`, `validation/labels/`, `test/labels/` - Label files
   - Ready for: YOLOv8, YOLOv11, Ultralytics

2. **COCO Format** (`coco_v1.0.0/`):
   - `annotations/train.json`, `validation.json`, `test.json`
   - Industry-standard format with bbox coordinates in pixels
   - Ready for: Detectron2, MMDetection, TensorFlow Object Detection API

3. **Dataset Metadata** (`metadata_v1.0.0.json`):
   - Version tracking and reproducibility information
   - Class distribution statistics across splits
   - Data quality metrics and validation results
   - Augmentation parameters and processing history

## Project Structure

```
data-pipeline/
├── src/
│   ├── common/           # Shared utilities and models
│   │   ├── azure_client.py    # Azure SDK client management
│   │   ├── config.py          # Configuration manager
│   │   ├── logger.py          # Centralized logging setup
│   │   └── models.py          # Data models and types
│   ├── bronze/           # Raw data ingestion layer
│   │   └── processor.py       # Data lake to blob storage
│   ├── silver/           # Data validation and metadata extraction  
│   │   └── processor.py       # Blob to SQL database processing
│   └── gold/             # ML-ready dataset generation
│       ├── processor.py       # Main gold layer orchestrator
│       ├── augmentor.py       # Image/label augmentation engine
│       ├── splitter.py        # Stratified data splitting
│       ├── exporter.py        # Multi-format dataset export
│       └── models.py          # Gold layer specific data models
├── config/
│   └── config.yaml       # Pipeline configuration
├── main.py              # CLI entry point
├── Dockerfile           # Container definition
├── docker-compose.yml   # Multi-container orchestration
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Quick Start

### 1. Prerequisites
- Azure Storage Account with Data Lake Gen2
- Azure SQL Database
- Azure Service Principal with appropriate permissions
- Docker installed locally

### 2. Configuration Setup

#### Environment Variables
```bash
# Copy example and edit with your credentials
cp .env.example .env

# Edit .env file:
AZURE_CLIENT_ID=your-service-principal-client-id
AZURE_CLIENT_SECRET=your-service-principal-secret  
AZURE_TENANT_ID=your-azure-tenant-id
```

#### Application Configuration
Edit `config/config.yaml`:
```yaml
storage:
  account_name: "mystorageaccount"        # Your storage account
  images_container: "images"               # Bronze images container
  labels_container: "labels"               # Bronze labels container
  data_lake_path: "raw-data"              # Source path in data lake

sql:
  server_name: "mysqlserver"              # Azure SQL Server name
  database_name: "datapipeline"           # Database name

gold:
  container: "gold-datasets"              # Gold layer output container
  dataset_version: "v1.0.0"              # Version for dataset tracking
  
  # Customize data splitting ratios
  data_split:
    train_ratio: 0.7
    validation_ratio: 0.2  
    test_ratio: 0.1
    
  # Configure augmentation parameters
  augmentation:
    rotation_range: 15.0                  # ±15 degrees
    brightness_range: [0.8, 1.2]         # 80% to 120%
    horizontal_flip: true                 # Enable horizontal flipping
    
  # Target image specifications for ML training
  image_specs:
    target_size: [640, 640]               # YOLOv8 default input size
    format: "RGB"
    normalization: "imagenet"
    
  # Export formats to generate
  export_formats: ["yolo", "coco"]

class_names:
  0: "defect_type1"                       # Customize for your defects
  1: "defect_type2" 
  2: "defect_type3"
```

### 3. Build and Run

```bash
# Build the pipeline image
docker build -t data-pipeline .

# Run individual layers (incremental mode by default)
docker run --env-file .env data-pipeline python main.py bronze   # Raw data ingestion
docker run --env-file .env data-pipeline python main.py silver  # Metadata extraction  
docker run --env-file .env data-pipeline python main.py gold    # ML dataset generation

# Force full processing (ignore incremental state)
docker run --env-file .env data-pipeline python main.py bronze --full

# Run complete pipeline
docker run --env-file .env data-pipeline python main.py all

# Show processing statistics
docker run --env-file .env data-pipeline python main.py --show-stats

# Reset processing state for a layer (forces full reprocessing)
docker run --env-file .env data-pipeline python main.py --reset-state bronze

# Or use docker-compose for easier management
docker-compose up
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

## Pipeline Outputs

### Bronze Layer Outputs
- **Images Container**: Original images copied from data lake
- **Labels Container**: YOLO format label files (.txt)
- **Processing Logs**: Transfer statistics and error reports

### Silver Layer Outputs  
- **Images Table**: Image metadata (name, URL, size, dimensions)
- **Labels Table**: Parsed annotations with class mappings
- **Data Relationships**: Foreign keys linking images to their labels
- **Quality Metrics**: Validation results and statistics

### Gold Layer Outputs
```
/gold-datasets/
├── yolo_v1.0.0/
│   ├── dataset.yaml                     # YOLOv8/v11 configuration
│   ├── train/labels/*.txt               # Training annotations
│   ├── validation/labels/*.txt          # Validation annotations
│   └── test/labels/*.txt               # Test annotations
│
├── coco_v1.0.0/
│   └── annotations/
│       ├── train.json                   # COCO training format
│       ├── validation.json              # COCO validation format  
│       └── test.json                   # COCO test format
│
└── metadata_v1.0.0.json               # Complete dataset metadata
```

**Dataset Metadata Example:**
```json
{
  "version": "v1.0.0",
  "created_at": "2025-10-22T10:30:00",
  "total_samples": {
    "train": 7000,
    "validation": 2000, 
    "test": 1000
  },
  "class_distribution": {
    "defect_type1": 4500,
    "defect_type2": 3200,
    "defect_type3": 2300
  },
  "image_specs": {
    "target_size": [640, 640],
    "format": "RGB",
    "normalization": "imagenet"
  },
  "augmentations_applied": [
    "rotation", "brightness", "contrast", "horizontal_flip"
  ]
}
```

## Using the Output for Model Training

### YOLOv8/v11 Training
```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov8n.pt')

# Train using generated dataset.yaml
results = model.train(
    data='/path/to/gold-datasets/yolo_v1.0.0/dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
```

### Detectron2 Training  
```python
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances

# Register dataset
register_coco_instances(
    "defects_train", 
    {}, 
    "/path/to/gold-datasets/coco_v1.0.0/annotations/train.json",
    "/path/to/images"
)

# Use in Detectron2 config
cfg.DATASETS.TRAIN = ("defects_train",)
```

## Monitoring and Troubleshooting

### Logging
All layers provide comprehensive logging:
- **Bronze**: Transfer progress, missing files, errors
- **Silver**: Metadata extraction, validation results, SQL operations  
- **Gold**: Augmentation statistics, export progress, quality metrics

### Common Issues

**Bronze Layer:**
- *Missing label files*: Pipeline continues, logs warnings
- *Authentication errors*: Check Azure credentials and permissions
- *Large file transfers*: Monitor progress logs, uses retry logic

**Silver Layer:**  
- *SQL connection issues*: Verify server name and managed identity setup
- *Corrupted images*: Logged but skipped, won't break pipeline
- *Invalid YOLO coordinates*: Validation catches and reports

**Gold Layer:**
- *Low data quality*: Check quality metrics in database
- *Augmentation failures*: Individual images skipped, process continues
- *Export errors*: Verify blob permissions and container access

### Performance Optimization

**For Large Datasets:**
- Use Azure Container Instances for parallel processing
- Increase blob storage throughput tiers  
- Configure SQL database for higher DTUs
- Enable connection pooling in production

**Memory Management:**
- Images processed individually to minimize memory usage
- Batch database operations for efficiency
- Configurable augmentation multipliers

### Extending the Pipeline

**Adding New Formats:**
1. Create new exporter in `src/gold/exporter.py`
2. Add format configuration to `config.yaml`
3. Update main processor to handle new format

**Custom Augmentations:**
1. Extend `DataAugmentor` class in `src/gold/augmentor.py`  
2. Add configuration parameters to `config.yaml`
3. Ensure bounding box transformations remain accurate

**Additional Layers:**
- **Platinum Layer**: Model training automation
- **Diamond Layer**: Model deployment and monitoring
- **Inference Layer**: Real-time prediction pipeline

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-layer`)
3. Follow existing code patterns and error handling
4. Add comprehensive logging and documentation
5. Test with sample data before submitting PR
