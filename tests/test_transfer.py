"""Tests use a fake extractor so we never download ResNet weights.

The fake extractor produces deterministic features that are linearly
separable by class — enough to verify the train → save → predict path
without taking on a 45 MB torchvision download in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from transfer_classifier import (
    ImageFolderDataset,
    TransferClassifier,
    generate_synthetic_dataset,
    train_classifier,
)
from transfer_classifier.training import evaluate_classifier


class FakeExtractor:
    """Embeds an image by hashing its filename into a small class-correlated vector."""

    model_name = "fake"
    dimension = 16

    def __init__(self, class_names: list[str]) -> None:
        self.class_names = class_names
        self._class_to_vec = {
            name: np.eye(len(class_names))[i] for i, name in enumerate(class_names)
        }

    def embed(self, images) -> np.ndarray:
        # Each call passes a list of tensors; we recover identity via the closure
        # rather than the tensor contents. The tests below build batches whose
        # ordering matches `_last_paths` set on the extractor.
        if not hasattr(self, "_last_paths"):
            raise RuntimeError("set extractor._last_paths before calling embed in tests")
        out = []
        for path in self._last_paths:
            class_name = Path(path).parent.name
            base = self._class_to_vec.get(class_name, np.zeros(len(self.class_names)))
            noise = np.random.default_rng(hash(str(path)) % (2**32)).normal(0, 0.05, size=len(self.class_names))
            vec = base + noise
            # pad to a fixed dimension for compatibility with downstream sklearn
            padded = np.zeros(self.dimension, dtype=np.float32)
            padded[: len(vec)] = vec
            out.append(padded)
        return np.stack(out).astype(np.float32)


@pytest.fixture
def shapes_dir(tmp_path: Path) -> Path:
    root = tmp_path / "shapes"
    generate_synthetic_dataset(root, n_per_class=12, image_size=64, random_state=0)
    return root


@pytest.fixture
def fake_dataset(shapes_dir: Path) -> ImageFolderDataset:
    return ImageFolderDataset.from_directory(shapes_dir)


def _bind_fake(extractor: FakeExtractor, dataset: ImageFolderDataset) -> None:
    """Patch the fake extractor to know which paths it's about to embed."""
    extractor._last_paths = [str(path) for path, _ in dataset.items]


def test_generate_synthetic_dataset_writes_three_classes(shapes_dir: Path):
    classes = sorted(d.name for d in shapes_dir.iterdir() if d.is_dir())
    assert classes == ["circle", "square", "triangle"]
    total_images = sum(1 for _ in shapes_dir.rglob("*.png"))
    assert total_images == 3 * 12


def test_image_folder_dataset_collects_items(fake_dataset: ImageFolderDataset):
    assert len(fake_dataset) == 36
    assert sorted(fake_dataset.class_names) == ["circle", "square", "triangle"]
    for path, label in fake_dataset.items:
        assert path.exists()
        assert 0 <= label <= 2


def test_image_folder_rejects_empty_root(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        ImageFolderDataset.from_directory(empty)


def test_train_classifier_with_fake_extractor(fake_dataset: ImageFolderDataset):
    extractor = FakeExtractor(class_names=fake_dataset.class_names)
    _bind_fake(extractor, fake_dataset)
    classifier, result = train_classifier(extractor, fake_dataset, C=2.0, random_state=0)
    # the fake extractor returns class-correlated features, so we should ace this
    assert result.test_accuracy > 0.8
    assert classifier.feature_dim == extractor.dimension
    assert classifier.class_names == fake_dataset.class_names


def test_classifier_save_load_roundtrip(tmp_path: Path, fake_dataset: ImageFolderDataset):
    extractor = FakeExtractor(class_names=fake_dataset.class_names)
    _bind_fake(extractor, fake_dataset)
    classifier, _ = train_classifier(extractor, fake_dataset, random_state=0)
    path = classifier.save(tmp_path / "c.pkl")
    reloaded = TransferClassifier.load(path)
    assert reloaded.class_names == classifier.class_names
    assert reloaded.feature_dim == classifier.feature_dim

    # predict on the same fake features must match
    _bind_fake(extractor, fake_dataset)
    feats = extractor.embed([])  # uses _last_paths
    np.testing.assert_array_equal(
        classifier.predict_from_features(feats),
        reloaded.predict_from_features(feats),
    )


def test_predict_with_extractor_returns_label_and_confidence(fake_dataset: ImageFolderDataset):
    extractor = FakeExtractor(class_names=fake_dataset.class_names)
    _bind_fake(extractor, fake_dataset)
    classifier, _ = train_classifier(extractor, fake_dataset, random_state=0)
    _bind_fake(extractor, fake_dataset)
    out = classifier.predict_with_extractor(extractor, [None] * len(fake_dataset))
    assert len(out) == len(fake_dataset)
    for label, conf in out:
        assert label in fake_dataset.class_names
        assert 0.0 <= conf <= 1.0


def test_evaluate_classifier_on_held_out(fake_dataset: ImageFolderDataset):
    extractor = FakeExtractor(class_names=fake_dataset.class_names)
    _bind_fake(extractor, fake_dataset)
    classifier, _ = train_classifier(extractor, fake_dataset, random_state=0)
    _bind_fake(extractor, fake_dataset)
    result = evaluate_classifier(classifier, extractor, fake_dataset)
    assert result.test_accuracy > 0.8
