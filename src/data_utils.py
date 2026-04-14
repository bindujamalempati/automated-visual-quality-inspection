from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class InspectionDataset(Dataset):
    def __init__(self, root_dir: str | Path, split: str, image_size: int = 128) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.classes = sorted([p.name for p in (self.root_dir / split).iterdir() if p.is_dir()])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples: list[Tuple[Path, int]] = []

        for class_name in self.classes:
            class_dir = self.root_dir / split / class_name
            for img_path in sorted(class_dir.glob("*.png")):
                self.samples.append((img_path, self.class_to_idx[class_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        image = Image.open(img_path).convert("RGB").resize((self.image_size, self.image_size))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        tensor = torch.tensor(arr, dtype=torch.float32)
        return tensor, label
