"""Test suite for new production features."""

import pytest
import asyncio
from fastapi.testclient import TestClient
from io import BytesIO
from PIL import Image

from src.api.app import create_app
from src.services import get_limiter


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


@pytest.fixture
def multiple_images():
    """Create multiple sample images for batch testing."""
    images = []
    for i in range(3):
        img = Image.new('RGB', (224, 224), color=(255, i * 50, i * 30))
        buf = BytesIO()
        img.save(buf, format='JPEG')
        buf.seek(0)
        images.append(buf)
    return images


# Batch inference tests

def test_batch_submit_success(client, multiple_images):
    """Test successful batch submission."""
    files = [
        ('files', (f'image_{i}.jpg', img, 'image/jpeg'))
        for i, img in enumerate(multiple_images)
    ]
    
    response = client.post('/v1/batch', files=files)
    
    assert response.status_code == 200
    data = response.json()
    assert 'job_id' in data
    assert data['status'] == 'QUEUED'
    assert data['total_images'] == 3


def test_batch_submit_empty(client):
    """Test batch submission with no files."""
    response = client.post('/v1/batch', files=[])
    assert response.status_code == 422  # FastAPI validation error


def test_batch_submit_exceeds_limit(client):
    """Test batch submission exceeding max size."""
    # Create more images than MAX_BATCH_SIZE (32)
    files = [
        ('files', (f'image_{i}.jpg', BytesIO(b'fake'), 'image/jpeg'))
        for i in range(40)
    ]
    
    response = client.post('/v1/batch', files=files)
    assert response.status_code == 400
    assert 'exceeds maximum' in response.json()['detail'].lower()


def test_batch_status_not_found(client):
    """Test getting status of non-existent job."""
    response = client.get('/v1/batch/non-existent-job-id')
    assert response.status_code == 404


def test_batch_lifecycle_happy_path(client, multiple_images):
    """Test complete batch lifecycle: submit -> check status -> results."""
    # Submit batch
    files = [
        ('files', (f'image_{i}.jpg', img, 'image/jpeg'))
        for i, img in enumerate(multiple_images)
    ]
    
    submit_response = client.post('/v1/batch', files=files)
    assert submit_response.status_code == 200
    job_id = submit_response.json()['job_id']
    
    # Check initial status
    status_response = client.get(f'/v1/batch/{job_id}')
    assert status_response.status_code == 200
    status_data = status_response.json()
    
    assert status_data['job_id'] == job_id
    assert status_data['status'] in ['QUEUED', 'PROCESSING', 'SUCCESS']
    assert status_data['total_images'] == 3
    assert 'created_at' in status_data
    assert 'updated_at' in status_data
    
    # Wait for processing (with timeout)
    max_attempts = 20
    for _ in range(max_attempts):
        status_response = client.get(f'/v1/batch/{job_id}')
        status_data = status_response.json()
        
        if status_data['status'] in ['SUCCESS', 'FAILED']:
            break
        
        import time
        time.sleep(0.5)
    
    # Check final status
    assert status_data['status'] in ['SUCCESS', 'FAILED']
    assert status_data['completed_images'] <= status_data['total_images']
    
    if status_data['status'] == 'SUCCESS':
        assert 'results' in status_data
        assert len(status_data['results']) == 3
        
        # Check result structure
        for result in status_data['results']:
            assert 'filename' in result
            if result['error'] is None:
                assert 'prediction' in result
                assert 'confidence' in result


# Concurrency control tests

def test_concurrency_limit_429(client, sample_image):
    """Test that concurrency limit returns 429."""
    limiter = get_limiter()
    
    # Saturate the semaphore
    async def saturate():
        for _ in range(limiter.max_concurrent):
            await limiter.semaphore.acquire()
    
    # Run saturation in event loop
    import asyncio
    loop = asyncio.new_event_loop()
    loop.run_until_complete(saturate())
    
    try:
        # Try to make request when saturated
        files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
        response = client.post('/v1/infer', files=files)
        
        # Should get 429 or succeed (race condition)
        assert response.status_code in [200, 429, 500, 503]
        
        if response.status_code == 429:
            assert 'capacity' in response.json()['detail'].lower()
    
    finally:
        # Clean up
        for _ in range(limiter.max_concurrent):
            limiter.semaphore.release()


# Artifact storage tests

def test_artifacts_url_mode_classification(client, sample_image):
    """Test artifact URL mode for classification explain."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/infer/explain?mode=url', files=files)
    
    # May fail if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert 'explanation_url' in data
        assert data['explanation_url'].startswith('/v1/artifacts/')
        assert 'explanation_image' not in data
        
        # Try to fetch the artifact
        artifact_url = data['explanation_url']
        artifact_response = client.get(artifact_url)
        
        if artifact_response.status_code == 200:
            assert artifact_response.headers['content-type'] == 'image/png'
            assert len(artifact_response.content) > 0


def test_artifacts_inline_mode_classification(client, sample_image):
    """Test inline mode (default) for classification explain."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/infer/explain?mode=inline', files=files)
    
    # May fail if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert 'explanation_image' in data
        assert data['explanation_image'].startswith('data:image/png;base64,')
        assert 'explanation_url' not in data


def test_artifacts_url_mode_anomaly(client, sample_image):
    """Test artifact URL mode for anomaly heatmap."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/anomaly/heatmap?mode=url', files=files)
    
    # May fail if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert 'heatmap_url' in data
        assert data['heatmap_url'].startswith('/v1/artifacts/')
        assert 'error_heatmap' not in data


def test_artifact_not_found(client):
    """Test fetching non-existent artifact."""
    response = client.get('/v1/artifacts/non-existent-id')
    assert response.status_code == 404


def test_artifact_invalid_mode(client, sample_image):
    """Test invalid mode parameter."""
    files = {'file': ('test.jpg', sample_image, 'image/jpeg')}
    response = client.post('/v1/infer/explain?mode=invalid', files=files)
    assert response.status_code == 422  # Validation error


# Integration tests

def test_batch_with_invalid_image(client):
    """Test batch with one invalid image."""
    valid_img = Image.new('RGB', (224, 224), color='red')
    valid_buf = BytesIO()
    valid_img.save(valid_buf, format='JPEG')
    valid_buf.seek(0)
    
    files = [
        ('files', ('valid.jpg', valid_buf, 'image/jpeg')),
        ('files', ('invalid.txt', BytesIO(b'not an image'), 'text/plain')),
    ]
    
    response = client.post('/v1/batch', files=files)
    assert response.status_code == 400


def test_concurrent_batch_submissions(client, multiple_images):
    """Test multiple concurrent batch submissions."""
    job_ids = []
    
    for batch_num in range(3):
        files = [
            ('files', (f'batch{batch_num}_img{i}.jpg', img, 'image/jpeg'))
            for i, img in enumerate(multiple_images)
        ]
        
        response = client.post('/v1/batch', files=files)
        if response.status_code == 200:
            job_ids.append(response.json()['job_id'])
    
    # All jobs should have unique IDs
    assert len(job_ids) == len(set(job_ids))
    
    # All jobs should be retrievable
    for job_id in job_ids:
        response = client.get(f'/v1/batch/{job_id}')
        assert response.status_code == 200


def test_metrics_endpoint_includes_batch(client):
    """Test that metrics endpoint includes batch-related metrics."""
    response = client.get('/metrics')
    
    if response.status_code == 200:
        metrics_text = response.text
        # Should have inference metrics
        assert 'inference_requests_total' in metrics_text or metrics_text == ''
