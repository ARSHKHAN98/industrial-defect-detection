# Project Structure

Complete directory structure of the Industrial Defect Inspection Platform.

```
industrial_defect_detector/
│
├── src/                                 # Source code
│   ├── __init__.py
│   │
│   ├── api/                            # REST API layer
│   │   ├── __init__.py
│   │   ├── app.py                      # FastAPI application factory
│   │   ├── routes.py                   # API endpoints (v1)
│   │   └── schemas.py                  # Pydantic models
│   │
│   ├── services/                       # Business logic
│   │   ├── __init__.py
│   │   ├── inference.py                # Inference service with caching
│   │   └── preprocessing.py            # Image preprocessing pipeline
│   │
│   ├── models/                         # Model management
│   │   ├── __init__.py
│   │   └── loader.py                   # Model loading and lifecycle
│   │
│   ├── config/                         # Configuration
│   │   ├── __init__.py
│   │   └── settings.py                 # Environment-based settings
│   │
│   ├── utils/                          # Utilities
│   │   ├── __init__.py
│   │   ├── logging.py                  # Structured logging
│   │   ├── metrics.py                  # Prometheus metrics
│   │   └── validation.py               # Input validation
│   │
│   ├── model.py                        # ResNet18 classifier
│   ├── anomaly_model.py                # Autoencoder
│   ├── dataset.py                      # PyTorch datasets
│   ├── train.py                        # Training script (classifier)
│   ├── train_anomaly.py                # Training script (anomaly)
│   ├── explainability.py               # Grad-CAM implementation
│   └── export_onnx.py                  # ONNX export
│
├── tests/                              # Test suite
│   ├── conftest.py                     # Test configuration
│   └── test_api.py                     # API endpoint tests
│
├── scripts/                            # Utility scripts
│   ├── __init__.py
│   ├── prepare_mvtec.py               # MVTec dataset preparation
│   ├── prepare_neu.py                 # NEU dataset preparation
│   ├── evaluate_model.py              # Model evaluation
│   ├── evaluate_anomaly.py            # Anomaly evaluation
│   ├── batch_inference.py             # Batch inference
│   └── inference_example.py           # Inference example
│
├── docs/                               # Documentation
│   ├── API.md                         # API reference
│   └── DEPLOYMENT.md                  # Deployment guide
│
├── monitoring/                         # Monitoring configs
│   └── prometheus.yml                 # Prometheus configuration
│
├── data/                               # Data directory
│   └── sample_manifest.csv            # Sample manifest
│
├── outputs/                            # Model outputs (not in git)
│   ├── model.pth                      # Trained classifier
│   ├── label_encoder.json             # Label mapping
│   └── anomaly/
│       ├── anomaly_model.pth          # Trained anomaly model
│       └── anomaly_config.json        # Anomaly config
│
├── config.py                           # Legacy config (deprecated)
├── requirements.txt                    # Production dependencies
├── requirements-dev.txt                # Development dependencies
├── pyproject.toml                      # Project configuration
├── .env.example                        # Environment template
├── .gitignore                          # Git ignore rules
├── Dockerfile                          # Production Docker image
├── docker-compose.yml                  # Docker Compose configuration
├── start.sh                            # Quick start script
├── README.md                           # Main documentation
└── LICENSE                             # MIT License
```

## Key Directories

### `/src`
Core application code following clean architecture:
- `api/` - HTTP interface (FastAPI routes, schemas)
- `services/` - Business logic (inference, preprocessing)
- `models/` - Model management (loading, caching)
- `config/` - Configuration management
- `utils/` - Cross-cutting concerns (logging, metrics, validation)

### `/tests`
Test suite using pytest:
- Unit tests for services
- Integration tests for API endpoints
- Fixtures and test utilities

### `/scripts`
Utility scripts for:
- Dataset preparation
- Model training
- Evaluation
- Batch processing

### `/docs`
Documentation:
- API reference
- Deployment guides
- Architecture diagrams

### `/monitoring`
Observability configurations:
- Prometheus scrape configs
- Grafana dashboards (optional)

## File Descriptions

### Core Application Files

**`src/api/app.py`**
- FastAPI application factory
- Middleware configuration
- Lifecycle management (startup/shutdown)
- Global exception handlers

**`src/api/routes.py`**
- Versioned API endpoints (`/v1`)
- Request validation
- Authentication
- Error handling

**`src/api/schemas.py`**
- Pydantic models for request/response validation
- Type safety
- API documentation

**`src/services/inference.py`**
- Inference orchestration
- Result caching
- Performance optimization
- Business logic

**`src/services/preprocessing.py`**
- Image preprocessing pipeline
- Transform management
- Input validation

**`src/models/loader.py`**
- Model lifecycle management
- Lazy loading
- Device management (CPU/GPU)
- Model caching

**`src/config/settings.py`**
- Environment-based configuration
- Type-safe settings
- Defaults and validation

**`src/utils/logging.py`**
- Structured JSON logging
- Request ID propagation
- Log levels and formatters

**`src/utils/metrics.py`**
- Prometheus metrics
- Performance tracking
- Error monitoring

**`src/utils/validation.py`**
- Input validation
- File type/size checks
- Error handling

### Training & Evaluation

**`src/train.py`**
- Supervised classifier training
- Transfer learning
- Checkpointing

**`src/train_anomaly.py`**
- Unsupervised anomaly training
- Threshold calculation
- Model saving

**`src/explainability.py`**
- Grad-CAM implementation
- Visualization utilities
- Heatmap generation

**`src/export_onnx.py`**
- ONNX model export
- Format conversion
- Optimization

### Configuration Files

**`requirements.txt`**
- Production dependencies
- Pinned versions
- Core libraries

**`requirements-dev.txt`**
- Development/testing dependencies
- pytest, coverage tools

**`.env.example`**
- Environment variable template
- Configuration documentation
- Security settings

**`Dockerfile`**
- Production-optimized container
- Multi-stage build (optional)
- Security hardening

**`docker-compose.yml`**
- Local development setup
- GPU support profile
- Monitoring stack profile

**`pyproject.toml`**
- Project metadata
- Tool configuration (pytest, coverage)
- Build system requirements

## Design Principles

### Separation of Concerns
- API layer handles HTTP
- Services handle business logic
- Models handle ML operations
- Config handles settings

### Dependency Injection
- Services injected via factory functions
- Easy mocking for tests
- Loose coupling

### Performance First
- Models loaded at startup
- In-memory caching
- Async/await support
- Connection pooling ready

### Observability
- Structured logging
- Prometheus metrics
- Request tracing
- Health checks

### Security
- API key authentication
- Input validation
- Non-root containers
- Secret management

## Adding New Features

### New API Endpoint

1. Add schema to `src/api/schemas.py`
2. Add route to `src/api/routes.py`
3. Add business logic to appropriate service
4. Add tests to `tests/test_api.py`
5. Update API documentation

### New Model Type

1. Create model class in `src/`
2. Add loading logic to `src/models/loader.py`
3. Create service in `src/services/`
4. Add API endpoint in `src/api/routes.py`
5. Add configuration options

### New Metric

1. Define metric in `src/utils/metrics.py`
2. Record metric in appropriate service/route
3. Update Prometheus config if needed
4. Add to Grafana dashboard

## Environment Variables

See `.env.example` for complete list. Key variables:

```bash
# Server
ENV=production
HOST=0.0.0.0
PORT=8000

# Security
API_KEY=your-key

# Models
MODEL_PATH=outputs/model.pth
ENCODER_PATH=outputs/label_encoder.json

# Performance
CACHE_SIZE=100
DEVICE=cuda

# Observability
LOG_LEVEL=INFO
ENABLE_METRICS=true
```

## Data Flow

```
Client Request
    ↓
FastAPI Route (/v1/infer)
    ↓
Authentication & Validation
    ↓
Image Preprocessing Service
    ↓
Inference Service (with cache check)
    ↓
Model Loader (GPU/CPU)
    ↓
PyTorch Model
    ↓
Result Processing
    ↓
Response Serialization
    ↓
Client Response
```

## Monitoring Flow

```
Request
    ↓
Metrics Middleware (record request)
    ↓
Processing
    ↓
Metrics Recording (latency, errors)
    ↓
Prometheus Scrapes /metrics
    ↓
Grafana Visualization
```
