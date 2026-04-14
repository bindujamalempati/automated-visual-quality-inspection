from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


CLASSES = ["good_item", "stain", "tear_or_hole", "surface_defect"]


def _cloth_background(size: int, rng: random.Random) -> Image.Image:
    base_color = tuple(rng.randint(150, 235) for _ in range(3))
    image = Image.new("RGB", (size, size), base_color)
    draw = ImageDraw.Draw(image)
    for offset in range(0, size, 10):
        line_color = tuple(max(0, c - rng.randint(8, 30)) for c in base_color)
        draw.line((0, offset, size, offset), fill=line_color, width=1)
    for offset in range(0, size, 12):
        line_color = tuple(min(255, c + rng.randint(5, 18)) for c in base_color)
        draw.line((offset, 0, offset, size), fill=line_color, width=1)
    for _ in range(120):
        x = rng.randint(0, size - 1)
        y = rng.randint(0, size - 1)
        shade = tuple(max(0, min(255, c + rng.randint(-15, 15))) for c in base_color)
        draw.point((x, y), fill=shade)
    return image.filter(ImageFilter.GaussianBlur(radius=0.5))


def _add_stain(image: Image.Image, rng: random.Random) -> Image.Image:
    draw = ImageDraw.Draw(image, "RGBA")
    cx, cy = rng.randint(24, 72), rng.randint(24, 72)
    for _ in range(rng.randint(2, 4)):
        rx, ry = rng.randint(8, 18), rng.randint(8, 18)
        color = (90, 60, 25, rng.randint(80, 130))
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=color)
        cx += rng.randint(-8, 8)
        cy += rng.randint(-8, 8)
    return image.filter(ImageFilter.GaussianBlur(radius=1.0))


def _add_tear(image: Image.Image, rng: random.Random) -> Image.Image:
    draw = ImageDraw.Draw(image)
    start = (rng.randint(10, 30), rng.randint(16, 78))
    points = [start]
    for i in range(1, 5):
        points.append((start[0] + i * rng.randint(8, 12), start[1] + rng.randint(-8, 8)))
    draw.line(points, fill=(20, 20, 20), width=rng.randint(3, 4))
    for x, y in points[1:-1]:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(35, 35, 35))
    return image.filter(ImageFilter.GaussianBlur(radius=0.3))


def _add_surface_defect(image: Image.Image, rng: random.Random) -> Image.Image:
    draw = ImageDraw.Draw(image)
    for _ in range(rng.randint(8, 14)):
        x1, y1 = rng.randint(6, 58), rng.randint(6, 58)
        length = rng.randint(8, 20)
        angle = rng.uniform(0, math.pi)
        x2 = int(x1 + length * math.cos(angle))
        y2 = int(y1 + length * math.sin(angle))
        draw.line((x1, y1, x2, y2), fill=(185, 185, 185), width=1)
    return image.filter(ImageFilter.GaussianBlur(radius=0.5))


def _make_image(label: str, size: int, rng: random.Random) -> Image.Image:
    image = _cloth_background(size=size, rng=rng)
    if label == "stain":
        image = _add_stain(image, rng)
    elif label == "tear_or_hole":
        image = _add_tear(image, rng)
    elif label == "surface_defect":
        image = _add_surface_defect(image, rng)
    return image


def generate_dataset(output_dir: str | Path, train_per_class: int = 24, val_per_class: int = 8, size: int = 96, seed: int = 42) -> None:
    rng = random.Random(seed)
    output_path = Path(output_dir)
    for split, count in (("train", train_per_class), ("val", val_per_class)):
        for class_name in CLASSES:
            class_dir = output_path / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            # clear existing pngs for reproducibility
            for old in class_dir.glob('*.png'):
                old.unlink()
            for i in range(count):
                img = _make_image(class_name, size=size, rng=rng)
                img.save(class_dir / f"{class_name}_{i:03d}.png")
