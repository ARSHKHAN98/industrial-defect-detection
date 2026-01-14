# Industrial Defect Inspection Platform

A production-grade, high-performance image inference API for real-time quality inspection in manufacturing and industrial environments.

## Overview

This platform provides low-latency, stateless REST APIs for image-based defect detection using:
- **Supervised Classification** — ResNet18 transfer learning for labeled defect types
- **Unsupervised Anomaly Detection** — Autoencoder-based detection for unknown defects
- **Visual Explainability** — Grad-CAM heatmaps showing defect locations
- **Edge Deployment Ready** — ONNX export for production inference

## Architecture

```
src/
├── api/                    # REST API layer
│   ├── app.py             # FastAPI application factory
│   ├── routes.py          # Versioned API endpoints (/v1)
│   └── schemas.py         # Pydantic request/response models
├── services/              # Business logic layer
│   ├── inference.py       # Inference service with caching
│   └── preprocessing.py   # Image preprocessing pipeline
├── models/                # Model management
│   └── loader.py          # Model loading and lifecycle
├── config/                # Configuration
│   └── settings.py        # Environment-based settings
└── utils/                 # Utilities
    ├── logging.py         # Structured logging
    ├── metrics.py         # Prometheus metrics
    └── validation.py      # Input validation
```

## Features

### Production-Ready APIs
- ✅ Versioned REST endpoints (`/v1`)
- ✅ Request/response validation with Pydantic
- ✅ API key authentication
- ✅ Request ID propagation
- ✅ CORS support

### Performance & Reliability
- ✅ Models loaded at startup (not per request)
- ✅ In-memory LRU caching for repeated inferences
- ✅ Async request handling
- ✅ Configurable timeouts
- ✅ Graceful error handling

### Observability
- ✅ `/health` and `/ready` endpoints
- ✅ Prometheus metrics (latency, throughput, errors)
- ✅ Structured JSON logging
- ✅ Request tracing with request IDs

### Security
- ✅ API key authentication
- ✅ Input validation (size, format)
- ✅ Non-root Docker containers
- ✅ Environment-based secrets

## Quick Start

### 1. Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env

# Edit .env to configure paths and settings
nano .env

# Start the server
./start.sh
```

The API will be available at:
- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Metrics: http://localhost:8000/metrics

### 2. Docker Deployment

```bash
# Build and start with docker-compose
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### 3. GPU Support

```bash
# Start GPU-enabled service
docker-compose --profile gpu up -d inference-api-gpu
```

## API Endpoints

### Health & Monitoring

#### `GET /`
Root health check

#### `GET /health`
Health check for load balancers
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "models": {
    "classifier": true,
    "anomaly": true
  }
}
```

#### `GET /ready`
Readiness check for Kubernetes

#### `GET /metrics`
Prometheus metrics endpoint

### Inference Endpoints

All inference endpoints require image upload via multipart/form-data with field name `file`.

#### `POST /v1/infer`
Classification inference

**Request:**
```bash
curl -X POST "http://localhost:8000/v1/infer" \
  -H "X-API-Key: your-api-key" \
  -F "file=@image.jpg"
```

**Response:**
```json
{
  "prediction": "defective",
  "confidence": 0.9234,
  "inference_time_ms": 15.2
}
```

#### `POST /v1/infer/explain`
Classification with Grad-CAM explanation

**Response:**
```json
{
  "prediction": "defective",
    "confidence": 0.9234,
  "inference_time_ms": 24.5,
    "explanation_image": "data:image/png;base64,..."
}
```

#### `POST /v1/anomaly`
Anomaly detection

**Response:**
```json
{
  "is_anomaly": true,
  "reconstruction_error": 0.042315,
  "threshold": 0.035000,
  "status": "anomaly_detected",
  "inference_time_ms": 18.3
}
```

#### `POST /v1/anomaly/heatmap`
Anomaly detection with error heatmap

**Response:**
```json
{
    "is_anomaly": true,
    "reconstruction_error": 0.042315,
    "threshold": 0.035000,
  "status": "anomaly_detected",
  "inference_time_ms": 22.7,
  "error_heatmap": "data:image/png;base64,..."
}
```

## Configuration

Environment variables (see `.env.example`):

### Server
- `ENV`: Environment (production/development)
- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)
- `DEBUG`: Debug mode (default: false)

### Security
- `API_KEY`: API key for authentication (optional)
- `CORS_ORIGINS`: Allowed CORS origins (default: *)

### Models
- `MODEL_PATH`: Path to classifier model
- `ENCODER_PATH`: Path to label encoder
- `ANOMALY_MODEL_PATH`: Path to anomaly model
- `ANOMALY_CONFIG_PATH`: Path to anomaly config

### Performance
- `CACHE_SIZE`: Cache size for inference results (default: 100)
- `CACHE_TTL`: Cache TTL in seconds (default: 300)
- `DEVICE`: Compute device (auto/cuda/cpu)
- `INFERENCE_TIMEOUT`: Request timeout in seconds (default: 30)

### Observability
- `LOG_LEVEL`: Logging level (INFO/DEBUG/WARNING)
- `ENABLE_METRICS`: Enable Prometheus metrics (default: true)

## Performance

### Latency Benchmarks

| Endpoint | GPU (RTX 3080) | CPU (i7-10700) |
|----------|----------------|----------------|
| Classification | 12-15 ms | 75-85 ms |
| Classification + Explain | 20-25 ms | 95-110 ms |
| Anomaly Detection | 15-18 ms | 85-95 ms |
| Anomaly + Heatmap | 20-25 ms | 100-115 ms |

### Throughput
- GPU: ~150-200 requests/second (batch size 1)
- CPU: ~10-15 requests/second (batch size 1)

### Optimization Tips
1. **Use GPU** for production workloads
2. **Enable caching** for repeated images
3. **Batch requests** when possible
4. **Use ONNX models** for edge deployment
5. **Scale horizontally** with load balancers

## Monitoring

### Prometheus Metrics

Available at `/metrics`:
- `inference_requests_total` - Total inference requests by endpoint and status
- `inference_latency_seconds` - Inference latency histogram
- `model_load_time_seconds` - Model loading time
- `active_requests` - Currently active requests
- `inference_errors_total` - Total errors by type

### Grafana Dashboard

Start monitoring stack:
```bash
docker-compose --profile monitoring up -d
```

Access Grafana at http://localhost:3000 (admin/admin)

## Testing

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# View coverage report
open htmlcov/index.html
```

## Training Models

### Classification Model

```bash
python src/train.py \
  --manifest data/manifest.csv \
  --image_root data/images \
  --output_dir outputs \
  --epochs 10
```

### Anomaly Detection Model

```bash
python src/train_anomaly.py \
  --image_dir data/normal_images \
  --output_dir outputs/anomaly \
  --epochs 50
```

### Export to ONNX

```bash
# Export classifier
python src/export_onnx.py \
  --model_type classifier \
  --model_path outputs/model.pth \
  --config_path outputs/label_encoder.json \
  --output outputs/model.onnx

# Export anomaly model
python src/export_onnx.py \
  --model_type autoencoder \
  --model_path outputs/anomaly/anomaly_model.pth \
  --config_path outputs/anomaly/anomaly_config.json \
  --output outputs/anomaly_model.onnx
```

## Deployment

### Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: defect-inspection-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: defect-inspection
  template:
    metadata:
      labels:
        app: defect-inspection
    spec:
      containers:
      - name: api
        image: defect-inspection:latest
        ports:
        - containerPort: 8000
        - containerPort: 9090
        env:
        - name: API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: api-key
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 10
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
```

### AWS ECS

```bash
# Build and push to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker build -t defect-inspection .
docker tag defect-inspection:latest <account>.dkr.ecr.us-east-1.amazonaws.com/defect-inspection:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/defect-inspection:latest

# Create ECS task definition and service
aws ecs create-service --cluster production --service-name defect-inspection ...
```

### Load Balancing

For production, use:
- **Nginx/HAProxy** for HTTP load balancing
- **Kubernetes Ingress** for cloud deployments
- **AWS ALB/NLB** for AWS deployments

## Security Best Practices

1. **Always set API_KEY** in production
2. **Use HTTPS** in production (terminate at load balancer)
3. **Limit CORS origins** to specific domains
4. **Set resource limits** in Docker/Kubernetes
5. **Rotate API keys** regularly
6. **Monitor for anomalous traffic**
7. **Keep dependencies updated**

## Troubleshooting

### Models not loading
```bash
# Check model files exist
ls -lh outputs/

# Check logs
docker-compose logs inference-api

# Verify environment variables
docker-compose exec inference-api env | grep MODEL
```

### High latency
- Check if GPU is being used: `DEVICE=cuda`
- Enable caching: `CACHE_SIZE=100`
- Scale horizontally with more replicas
- Consider ONNX export for optimized inference

### Memory issues
- Reduce `CACHE_SIZE`
- Limit concurrent requests at load balancer
- Increase container memory limits

## License

MIT License - see LICENSE file

## Support

For issues and questions:
- GitHub Issues: [your-repo/issues](https://github.com/your-repo/issues)
- Documentation: [Full API docs](http://localhost:8000/docs)
