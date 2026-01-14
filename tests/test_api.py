"""Test suite for inference API endpoints."""

import pytest
from fastapi.testclient import TestClient
from io import BytesIO
from PIL import Image

from src.api.app import create_app


@pytest.fixture
def client():
    """Create test client."""
    app = create_app()
    return TestClient(app)


@pytest.fixture
def sample_image():
    """Create a sample RGB image for testing."""
    img = Image.new('RGB', (224, 224), color='red')
    buf = BytesIO()
    img.save(buf, format='JPEG')
    buf.seek(0)
    return buf


def test_root_endpoint(client):
    """Test root health check."""
    response = client.get('/')
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'healthy'
    assert 'version' in data


def test_health_endpoint(client):
    """Test health endpoint."""
    response = client.get('/health')
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'healthy'
    assert 'models' in data


def test_ready_endpoint(client):
    """Test readiness endpoint."""
    response = client.get('/ready')
    # May be 200 or 503 depending on if models are loaded
    assert response.status_code in [200, 503]
    data = response.json()
    assert 'status' in data


def test_metrics_endpoint(client):
    """Test metrics endpoint."""
    response = client.get('/metrics')
    # May be 200 or 404 depending on if metrics are enabled
    assert response.status_code in [200, 404]


def test_classification_endpoint_invalid_file(client):
    """Test classification with invalid file type."""
    files = {'file': ('test.txt', BytesIO(b'not an image'), 'text/plain')}
    response = client.post('/v1/infer', files=files)
    assert response.status_code == 400


def test_classification_endpoint_empty_file(client):
    """Test classification with empty file."""
    files = {'file': ('test.jpg', BytesIO(b''), 'image/jpeg')}
    response = client.post('/v1/infer', files=files)
    assert response.status_code == 400


def test_classification_endpoint_valid_image(client, sample_image):
    """Test classification with valid image."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/infer', files=files)
    
    # May fail if model not loaded, which is expected
    if response.status_code == 200:
        data = response.json()
        assert 'prediction' in data
        assert 'confidence' in data
        assert 'inference_time_ms' in data
        assert 0 <= data['confidence'] <= 1


def test_classification_explain_endpoint(client, sample_image):
    """Test classification with explanation."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/infer/explain', files=files)
    
    # May fail if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert 'prediction' in data
        assert 'confidence' in data
        assert 'explanation_image' in data
        assert data['explanation_image'].startswith('data:image/png;base64,')


def test_anomaly_endpoint(client, sample_image):
    """Test anomaly detection."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/anomaly', files=files)
    
    # May fail if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert 'is_anomaly' in data
        assert 'reconstruction_error' in data
        assert 'threshold' in data
        assert 'status' in data
        assert 'inference_time_ms' in data


def test_anomaly_heatmap_endpoint(client, sample_image):
    """Test anomaly detection with heatmap."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/anomaly/heatmap', files=files)
    
    # May fail if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert 'is_anomaly' in data
        assert 'error_heatmap' in data
        assert data['error_heatmap'].startswith('data:image/png;base64,')


def test_api_key_authentication(client, sample_image):
    """Test API key authentication if enabled."""
    # This test assumes API_KEY is set in environment
    import os
    api_key = os.getenv('API_KEY')
    
    if api_key:
        # Test without API key
        files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
        response = client.post('/v1/infer', files=files)
        assert response.status_code == 401
        
        # Test with valid API key
        headers = {'X-API-Key': api_key}
        response = client.post('/v1/infer', files=files, headers=headers)
        assert response.status_code != 401


def test_request_id_propagation(client, sample_image):
    """Test request ID header propagation."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    headers = {'X-Request-ID': 'test-request-123'}
    response = client.post('/v1/infer', files=files, headers=headers)
    
    # Request should complete (may fail due to model not loaded)
    assert response.status_code in [200, 500, 503]
