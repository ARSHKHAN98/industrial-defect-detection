# API Reference

Complete API reference for the Industrial Defect Inspection Platform.

## Base URL

```
http://localhost:8000
```

## Authentication

API key authentication (optional, configured via `API_KEY` environment variable):

```bash
curl -H "X-API-Key: your-api-key" http://localhost:8000/v1/infer
```

## Headers

### Request Headers
- `X-API-Key`: API key for authentication (if enabled)
- `X-Request-ID`: Optional request ID for tracing
- `Content-Type`: multipart/form-data (for image uploads)

### Response Headers
- `Content-Type`: application/json

## Status Codes

- `200 OK`: Success
- `400 Bad Request`: Invalid input (wrong format, size, etc.)
- `401 Unauthorized`: Missing or invalid API key
- `500 Internal Server Error`: Server error
- `503 Service Unavailable`: Models not loaded

## Endpoints

### Health & Monitoring

#### GET /
Root health check

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0"
}
```

#### GET /health
Detailed health check

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "environment": "production",
  "models": {
    "classifier": true,
    "anomaly": true
  }
}
```

#### GET /ready
Readiness probe (returns 503 if models not loaded)

**Success Response:**
```json
{
  "status": "ready",
  "models": {
    "classifier": true,
    "anomaly": true
  }
}
```

**Not Ready Response (503):**
```json
{
  "status": "not_ready",
  "reason": "No models loaded"
}
```

#### GET /metrics
Prometheus metrics in text format

### Classification

#### POST /v1/infer
Perform image classification

**Parameters:**
- `file` (required): Image file (JPEG, PNG, BMP)

**Example:**
```bash
curl -X POST "http://localhost:8000/v1/infer" \
  -H "X-API-Key: your-key" \
  -F "file=@defect.jpg"
```

**Response:**
```json
{
  "prediction": "defective",
  "confidence": 0.9234,
  "inference_time_ms": 15.2
}
```

#### POST /v1/infer/explain
Classification with visual explanation

**Parameters:**
- `file` (required): Image file

**Response:**
```json
{
  "prediction": "defective",
  "confidence": 0.9234,
  "inference_time_ms": 24.5,
  "explanation_image": "data:image/png;base64,iVBORw0KG..."
}
```

The `explanation_image` is a base64-encoded PNG showing Grad-CAM heatmap overlay.

### Anomaly Detection

#### POST /v1/anomaly
Detect anomalies using reconstruction error

**Parameters:**
- `file` (required): Image file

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

**Status values:**
- `"normal"`: No anomaly detected
- `"anomaly_detected"`: Anomaly detected

#### POST /v1/anomaly/heatmap
Anomaly detection with error heatmap

**Parameters:**
- `file` (required): Image file

**Response:**
```json
{
  "is_anomaly": true,
  "reconstruction_error": 0.042315,
  "threshold": 0.035000,
  "status": "anomaly_detected",
  "inference_time_ms": 22.7,
  "error_heatmap": "data:image/png;base64,iVBORw0KG..."
}
```

## Error Responses

All errors follow this format:

```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Errors

**400 Bad Request:**
```json
{
  "detail": "Invalid image format. Allowed: image/jpeg, image/jpg, image/png, image/bmp"
}
```

**401 Unauthorized:**
```json
{
  "detail": "Invalid or missing API key"
}
```

**500 Internal Server Error:**
```json
{
  "detail": "Inference failed: model error"
}
```

**503 Service Unavailable:**
```json
{
  "detail": "Classifier model not loaded"
}
```

## Rate Limits

No built-in rate limiting. Implement at load balancer or API gateway level.

## Image Requirements

- **Formats**: JPEG, PNG, BMP
- **Max Size**: 10 MB (configurable via `MAX_IMAGE_SIZE_MB`)
- **Recommended**: 224x224 pixels (images are automatically resized)

## Caching

Inference results are cached based on image content hash:
- **Cache Size**: Configurable via `CACHE_SIZE` (default: 100)
- **TTL**: Configurable via `CACHE_TTL` (default: 300 seconds)

## Performance

### Timeouts
- **Inference Timeout**: 30 seconds (configurable via `INFERENCE_TIMEOUT`)

### Concurrency
- Async endpoints support concurrent requests
- Use load balancer to distribute across multiple instances

## Client Examples

### Python

```python
import requests

url = "http://localhost:8000/v1/infer"
headers = {"X-API-Key": "your-key"}

with open("defect.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post(url, files=files, headers=headers)
    
print(response.json())
```

### cURL

```bash
curl -X POST "http://localhost:8000/v1/infer" \
  -H "X-API-Key: your-key" \
  -F "file=@defect.jpg"
```

### JavaScript (Node.js)

```javascript
const FormData = require('form-data');
const fs = require('fs');
const fetch = require('node-fetch');

const form = new FormData();
form.append('file', fs.createReadStream('defect.jpg'));

fetch('http://localhost:8000/v1/infer', {
  method: 'POST',
  headers: {
    'X-API-Key': 'your-key'
  },
  body: form
})
.then(res => res.json())
.then(data => console.log(data));
```

## Interactive Documentation

Visit http://localhost:8000/docs for interactive Swagger UI documentation.
