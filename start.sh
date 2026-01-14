#!/bin/bash
# Quick start script for local development

set -e

echo "=== Industrial Defect Inspection Platform - Quick Start ==="

# Check if models exist
if [ ! -f "outputs/model.pth" ] && [ ! -f "outputs/anomaly/anomaly_model.pth" ]; then
    echo "Warning: No trained models found in outputs/"
    echo "Please train a model first or place pre-trained models in outputs/"
    echo ""
fi

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Copy environment file if not exists
if [ ! -f ".env" ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
fi

# Start the server
echo ""
echo "Starting inference API server..."
echo "API will be available at: http://localhost:8000"
echo "API docs at: http://localhost:8000/docs"
echo "Metrics at: http://localhost:8000/metrics"
echo ""

uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
