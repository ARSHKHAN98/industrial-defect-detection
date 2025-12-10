# Industrial Surface Defect Detector

A production-ready PyTorch system for detecting surface defects in industrial images, featuring:

- **Supervised Classification** — ResNet18 transfer learning for labeled datasets
- **Unsupervised Anomaly Detection** — Autoencoder that learns "normal", flags deviations
- **Visual Explainability** — Grad-CAM heatmaps showing WHERE defects are detected
- **Edge Deployment** — ONNX export for Jetson, OpenVINO, mobile devices

---

## What Makes This Different

| Feature | Standard Approach | This Project |
|---------|------------------|--------------|
| Detection Method | Classification only | Classification + Anomaly Detection |
| Labels Required | Yes, for all defects | No (anomaly mode trains on normal only) |
| Explainability | Black box | Grad-CAM heatmaps |
| Deployment | PyTorch only | ONNX export for edge |
| New Defect Types | Requires retraining | Anomaly mode catches unknown defects |

---

## Model Architecture

### 1. Supervised Classifier (ResNet18)

Fine-tuned ResNet18 for binary classification:
- Pretrained on ImageNet (1.2M images)
- Final layer replaced for 2-class output
- Best when you have labeled defect examples

### 2. Unsupervised Anomaly Detector (Convolutional Autoencoder)

```
Input Image → Encoder → Latent Space (128-dim) → Decoder → Reconstructed Image
                                ↓
                     Reconstruction Error = Anomaly Score
```

- Trained ONLY on normal images
- Learns to reconstruct normal patterns
- High reconstruction error = anomaly
- **Catches defects you've never seen before**

---

## Installation

```bash
cd industrial_defect_detector
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- CUDA GPU recommended (CPU works but slower)

---

## Data Format

### For Classification (train.py)

CSV manifest with labeled data:

```csv
path,label
images/part_001.jpg,normal
images/part_002.jpg,defective
```

### For Anomaly Detection (train_anomaly.py)

Just a folder of normal images — no labels needed:

```
data/normal_images/
├── part_001.jpg
├── part_002.jpg
└── ...
```

---

## Training

### Option 1: Supervised Classification

```bash
python src/train.py \
    --manifest data/manifest.csv \
    --image_root data/images \
    --output_dir outputs \
    --epochs 10 \
    --batch_size 16
```

**Outputs:**
- `outputs/model.pth`
- `outputs/label_encoder.json`

### Option 2: Unsupervised Anomaly Detection

```bash
python src/train_anomaly.py \
    --image_dir data/normal_images \
    --output_dir outputs/anomaly \
    --epochs 50 \
    --batch_size 16
```

**Outputs:**
- `outputs/anomaly/anomaly_model.pth`
- `outputs/anomaly/anomaly_config.json` (includes threshold)

---

## Generating Explanations

Visualize what the model sees:

```bash
python src/explainability.py \
    --image test_image.jpg \
    --model_path outputs/model.pth \
    --encoder_path outputs/label_encoder.json \
    --output explanation.png
```

Produces side-by-side: Original | Grad-CAM Heatmap

---

## Edge Deployment (ONNX Export)

### Export Classifier

```bash
python src/export_onnx.py \
    --model_type classifier \
    --model_path outputs/model.pth \
    --config_path outputs/label_encoder.json \
    --output outputs/model.onnx \
    --verify
```

### Export Anomaly Model

```bash
python src/export_onnx.py \
    --model_type autoencoder \
    --model_path outputs/anomaly/anomaly_model.pth \
    --config_path outputs/anomaly/anomaly_config.json \
    --output outputs/anomaly_model.onnx \
    --verify
```

ONNX models run on:
- NVIDIA Jetson (TensorRT)
- Intel OpenVINO
- ONNX Runtime
- Raspberry Pi (with quantization)

---

## API Server

Start the server:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### Endpoints

#### 1. Health Check
```bash
curl http://localhost:8000/
```

#### 2. Classification
```bash
curl -X POST "http://localhost:8000/predict" \
    -F "file=@test_image.jpg"
```

Response:
```json
{
    "label": "defective",
    "confidence": 0.9234
}
```

#### 3. Classification with Explanation
```bash
curl -X POST "http://localhost:8000/predict/explain" \
    -F "file=@test_image.jpg"
```

Response:
```json
{
    "label": "defective",
    "confidence": 0.9234,
    "explanation_image": "data:image/png;base64,..."
}
```

#### 4. Anomaly Detection
```bash
curl -X POST "http://localhost:8000/anomaly" \
    -F "file=@test_image.jpg"
```

Response:
```json
{
    "is_anomaly": true,
    "reconstruction_error": 0.042315,
    "threshold": 0.035000,
    "status": "anomaly_detected"
}
```

#### 5. Anomaly Detection with Heatmap
```bash
curl -X POST "http://localhost:8000/anomaly/visualize" \
    -F "file=@test_image.jpg"
```

Response includes error heatmap showing anomalous regions.

---

## Project Structure

```
industrial_defect_detector/
├── README.md
├── requirements.txt
├── data/
│   └── sample_manifest.csv
├── src/
│   ├── __init__.py
│   ├── dataset.py              # PyTorch Dataset for labeled data
│   ├── model.py                # ResNet18 classifier builder
│   ├── train.py                # Supervised training script
│   ├── anomaly_model.py        # Convolutional Autoencoder
│   ├── train_anomaly.py        # Unsupervised anomaly training
│   ├── explainability.py       # Grad-CAM implementation
│   └── export_onnx.py          # ONNX export for edge deployment
├── api/
│   └── app.py                  # FastAPI server with all endpoints
└── outputs/                    # Generated after training
    ├── model.pth
    ├── label_encoder.json
    └── anomaly/
        ├── anomaly_model.pth
        └── anomaly_config.json
```

---

## Using Real Datasets

### MVTec Anomaly Detection Dataset
- https://www.mvtec.com/company/research/datasets/mvtec-ad
- 15 industrial categories
- Anomaly detection benchmark

### DAGM Dataset
- Synthetic textile defects
- Good for initial experiments

### NEU Surface Defect Database
- Steel surface defects
- Classification task

---

## When to Use What

| Scenario | Approach |
|----------|----------|
| Have labeled defect examples | Use `train.py` (classifier) |
| Only have normal images | Use `train_anomaly.py` (autoencoder) |
| Need to catch unknown defect types | Use anomaly detection |
| Need to explain decisions | Use `/predict/explain` endpoint |
| Deploying to edge device | Export to ONNX |

---

## Performance

### Classifier (ResNet18)
- Model size: ~45MB
- Inference: ~15ms (GPU), ~80ms (CPU)
- Typical accuracy: 95-99% with good data

### Anomaly Detector (Autoencoder)
- Model size: ~25MB
- Inference: ~20ms (GPU), ~100ms (CPU)
- No labeled defects required

---

## License

MIT License
