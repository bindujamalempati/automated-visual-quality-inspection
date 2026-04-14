from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from src.features import extract_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True, help='Path to image')
    parser.add_argument('--model', default='models/inspection_model.pkl', help='Path to saved model')
    args = parser.parse_args()

    with open(Path(args.model), 'rb') as f:
        bundle = pickle.load(f)

    features = extract_features(Path(args.image), image_size=bundle.get('image_size', 96)).reshape(1, -1)
    probs = bundle['model'].predict_proba(features)[0]
    classes = bundle['classes']
    pred_idx = int(probs.argmax())
    print({
        'predicted_class': classes[pred_idx],
        'confidence': round(float(probs[pred_idx]), 4),
        'probabilities': {classes[i]: round(float(p), 4) for i, p in enumerate(probs)},
    })


if __name__ == '__main__':
    main()
