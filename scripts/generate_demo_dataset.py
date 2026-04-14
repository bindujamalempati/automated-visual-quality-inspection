from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.synthetic_data import generate_dataset


if __name__ == "__main__":
    root = PROJECT_ROOT / "data"
    generate_dataset(root)
    print(f"Synthetic dataset created at: {root}")
