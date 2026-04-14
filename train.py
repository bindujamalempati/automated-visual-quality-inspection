from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from src.features import extract_features
from src.synthetic_data import CLASSES, generate_dataset


def load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    class_names = sorted([p.name for p in (root / split).iterdir() if p.is_dir()])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    for class_name in class_names:
        for img_path in sorted((root / split / class_name).glob('*.png')):
            xs.append(extract_features(img_path))
            ys.append(class_to_idx[class_name])
    return np.vstack(xs), np.array(ys)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / 'data'
    models_dir = project_root / 'models'
    outputs_dir = project_root / 'outputs'
    models_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    print('Generating synthetic demo dataset...')
    generate_dataset(data_dir)

    x_train, y_train = load_split(data_dir, 'train')
    x_val, y_val = load_split(data_dir, 'val')

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(x_train, y_train)

    preds = model.predict(x_val)
    probs = model.predict_proba(x_val)
    acc = accuracy_score(y_val, preds)
    report = classification_report(y_val, preds, target_names=sorted(CLASSES), output_dict=True)

    with open(models_dir / 'inspection_model.pkl', 'wb') as f:
        pickle.dump({
            'model': model,
            'classes': sorted(CLASSES),
            'feature_type': 'handcrafted_visual_features',
            'image_size': 96,
        }, f)

    with open(outputs_dir / 'training_metrics.json', 'w', encoding='utf-8') as f:
        json.dump({
            'validation_accuracy': round(float(acc), 4),
            'num_train_samples': int(x_train.shape[0]),
            'num_val_samples': int(x_val.shape[0]),
            'classification_report': report,
        }, f, indent=2)

    print(f'Validation accuracy: {acc:.4f}')
    print(f"Saved model to {models_dir / 'inspection_model.pkl'}")


if __name__ == '__main__':
    main()
