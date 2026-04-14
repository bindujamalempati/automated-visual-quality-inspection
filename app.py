from __future__ import annotations

from io import BytesIO
from pathlib import Path
import pickle
import tempfile

from fastapi import FastAPI, File, UploadFile
from PIL import Image

from src.features import extract_features

app = FastAPI(title='Automated Visual Quality Inspection API')

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / 'models' / 'inspection_model.pkl'

if MODEL_PATH.exists():
    with open(MODEL_PATH, 'rb') as f:
        bundle = pickle.load(f)
else:
    bundle = None


@app.get('/')
def healthcheck() -> dict:
    return {
        'status': 'ok',
        'model_loaded': bundle is not None,
        'message': 'Run python train.py first if model is missing.',
    }


@app.post('/predict')
async def predict(file: UploadFile = File(...)) -> dict:
    if bundle is None:
        return {'error': 'Model not found. Run python train.py first.'}

    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix='.png', delete=True) as tmp:
        image = Image.open(BytesIO(content)).convert('RGB')
        image.save(tmp.name)
        features = extract_features(tmp.name, image_size=bundle.get('image_size', 96)).reshape(1, -1)

    probs = bundle['model'].predict_proba(features)[0]
    classes = bundle['classes']
    pred_idx = int(probs.argmax())
    return {
        'predicted_class': classes[pred_idx],
        'confidence': round(float(probs[pred_idx]), 4),
        'probabilities': {classes[i]: round(float(p), 4) for i, p in enumerate(probs)},
    }
