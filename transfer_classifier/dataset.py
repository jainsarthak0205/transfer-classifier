"""ImageFolder-style dataset loader and a bundled synthetic-shapes generator."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _image_transform(image_size: int = 224):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_image_as_tensor(path: str | Path, image_size: int = 224):
    """Open ``path`` and return a ``(3, image_size, image_size)`` tensor."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    return _image_transform(image_size)(img)


@dataclass
class ImageFolderDataset:
    """A dataset organized as ``root/<class_name>/*.{png,jpg,...}``.

    Compatible with both training and inference: ``items`` is a list of
    ``(path, class_index)`` pairs that callers iterate over.
    """

    root: Path
    class_names: list[str] = field(default_factory=list)
    items: list[tuple[Path, int]] = field(default_factory=list)

    @classmethod
    def from_directory(cls, root: str | Path) -> "ImageFolderDataset":
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"dataset root not found: {root}")
        class_names = sorted(
            d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")
        )
        if not class_names:
            raise ValueError(f"no class subdirectories found under {root}")
        items: list[tuple[Path, int]] = []
        for idx, name in enumerate(class_names):
            class_dir = root / name
            for ext_file in sorted(class_dir.iterdir()):
                if ext_file.suffix.lower() in SUPPORTED_EXTENSIONS:
                    items.append((ext_file, idx))
        if not items:
            raise ValueError(f"no images found under {root}")
        return cls(root=root, class_names=class_names, items=items)

    def __len__(self) -> int:
        return len(self.items)


def generate_synthetic_dataset(
    root: str | Path,
    *,
    classes: tuple[str, ...] = ("circle", "square", "triangle"),
    n_per_class: int = 20,
    image_size: int = 96,
    random_state: int = 0,
) -> Path:
    """Write a small synthetic shape dataset under ``root``.

    Each class is a different geometric primitive on a randomly colored
    background. Just enough for a transfer-learning demo to actually
    classify above chance — and entirely offline.
    """
    from PIL import Image, ImageDraw

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(random_state)
    for class_idx, class_name in enumerate(classes):
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            bg = (
                rng.randint(50, 220),
                rng.randint(50, 220),
                rng.randint(50, 220),
            )
            img = Image.new("RGB", (image_size, image_size), bg)
            draw = ImageDraw.Draw(img)
            fg = (
                rng.randint(0, 255),
                rng.randint(0, 255),
                rng.randint(0, 255),
            )
            margin = image_size // 6
            x0, y0 = rng.randint(0, margin), rng.randint(0, margin)
            x1 = rng.randint(image_size - margin, image_size - 1)
            y1 = rng.randint(image_size - margin, image_size - 1)
            if class_name == "circle":
                draw.ellipse([x0, y0, x1, y1], fill=fg)
            elif class_name == "square":
                draw.rectangle([x0, y0, x1, y1], fill=fg)
            elif class_name == "triangle":
                draw.polygon(
                    [(x0, y1), (x1, y1), ((x0 + x1) // 2, y0)], fill=fg
                )
            else:
                # default: a colored ellipse with the class index as a salt
                draw.ellipse([x0, y0, x1, y1], fill=fg)
            img.save(class_dir / f"{class_name}_{i:03d}.png")
    return root
