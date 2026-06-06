"""transfer_classifier — pretrained CNN features + sklearn head for image classification."""

from .extractor import ResNetFeatureExtractor
from .dataset import (
    ImageFolderDataset,
    generate_synthetic_dataset,
    load_image_as_tensor,
)
from .classifier import TransferClassifier
from .training import train_classifier, evaluate_classifier, ClassifierResult

__all__ = [
    "ResNetFeatureExtractor",
    "ImageFolderDataset",
    "generate_synthetic_dataset",
    "load_image_as_tensor",
    "TransferClassifier",
    "train_classifier",
    "evaluate_classifier",
    "ClassifierResult",
]
__version__ = "0.1.0"
