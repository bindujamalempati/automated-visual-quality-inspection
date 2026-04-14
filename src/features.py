from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def extract_features(image_path: str | Path, image_size: int = 96) -> np.ndarray:
    image = Image.open(image_path).convert('RGB').resize((image_size, image_size))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)

    # Basic visual statistics
    mean_rgb = arr.mean(axis=(0, 1))
    std_rgb = arr.std(axis=(0, 1))
    gray_mean = np.array([gray.mean()], dtype=np.float32)
    gray_std = np.array([gray.std()], dtype=np.float32)

    # Dark region ratio, useful for tears/stains
    dark_ratio = np.array([(gray < 0.35).mean()], dtype=np.float32)
    mid_dark_ratio = np.array([((gray >= 0.35) & (gray < 0.55)).mean()], dtype=np.float32)

    # Edge-like gradients
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    grads = np.array([gx, gy], dtype=np.float32)

    # Center patch statistics
    c0, c1 = image_size // 4, 3 * image_size // 4
    center = gray[c0:c1, c0:c1]
    center_stats = np.array([center.mean(), center.std()], dtype=np.float32)

    # Histogram bins
    hist, _ = np.histogram(gray, bins=8, range=(0.0, 1.0), density=True)
    hist = hist.astype(np.float32)

    return np.concatenate([mean_rgb, std_rgb, gray_mean, gray_std, dark_ratio, mid_dark_ratio, grads, center_stats, hist])
