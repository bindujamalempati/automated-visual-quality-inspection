# Automated Visual Quality Inspection for Resale Inventory

A lightweight portfolio implementation for visual defect inspection using synthetic resale-style fabric images, a CNN-based classifier, and a FastAPI inference endpoint.

## What this project does
- Generates a demo dataset with 4 classes:
  - `good_item`
  - `stain`
  - `tear_or_hole`
  - `surface_defect`
- Trains a compact visual defect classifier using handcrafted image features + Random Forest
- Saves a reusable model artifact
- Exposes inference through a FastAPI `/predict` endpoint

## Why this repo exists
This project is designed as a clean portfolio version of a production-style visual inspection workflow for resale inventory. It demonstrates the end-to-end flow from data generation and feature extraction to model training and API serving.

## Project structure
```text
automated_visual_quality_inspection/
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── data/
├── models/
├── outputs/
├── sample_images/
├── scripts/
│   └── generate_demo_dataset.py
└── src/
    ├── data_utils.py
    ├── model.py
    └── synthetic_data.py
```

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/generate_demo_dataset.py
python train.py
python predict.py --image sample_images/stain_demo.png
uvicorn app:app --reload
```

## API usage
Open `http://127.0.0.1:8000/docs` after running Uvicorn.

Or use curl:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_images/stain_demo.png"
```

## Notes
- The dataset is synthetic so the repo is fully runnable without external downloads.
- For a stronger production version, you can replace the feature-based model with a pretrained CNN backbone such as EfficientNet-B0.
- This project focuses on a simple and demonstrable workflow for recruiter validation.
