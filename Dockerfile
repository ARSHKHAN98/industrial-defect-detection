# Industrial Defect Detector - Production Container
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY api/ ./api/

# Create outputs directory
RUN mkdir -p outputs/anomaly

# Environment variables
ENV MODEL_PATH=outputs/model.pth
ENV ENCODER_PATH=outputs/label_encoder.json
ENV ANOMALY_MODEL_PATH=outputs/anomaly/anomaly_model.pth
ENV ANOMALY_CONFIG_PATH=outputs/anomaly/anomaly_config.json

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Run the API server
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]

