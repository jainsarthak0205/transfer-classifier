"""Training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from .classifier import TransferClassifier
from .dataset import ImageFolderDataset, load_image_as_tensor


@dataclass
class ClassifierResult:
    train_accuracy: float
    test_accuracy: float
    report: str


def _extract_all(extractor, dataset: ImageFolderDataset) -> tuple[np.ndarray, np.ndarray]:
    """Embed every image in ``dataset`` and return ``(features, labels)``."""
    images = [load_image_as_tensor(path) for path, _ in dataset.items]
    features = extractor.embed(images)
    labels = np.array([label for _, label in dataset.items], dtype=int)
    return features, labels


def train_classifier(
    extractor,
    dataset: ImageFolderDataset,
    *,
    C: float = 1.0,
    test_size: float = 0.25,
    random_state: int = 0,
    verbose: bool = False,
) -> tuple[TransferClassifier, ClassifierResult]:
    """Train a logistic-regression head on top of ``extractor`` features."""
    features, labels = _extract_all(extractor, dataset)

    # stratified split with a single-sample guardrail
    can_stratify = len(set(labels)) > 1 and min(np.bincount(labels)) >= 2
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels if can_stratify else None,
    )
    head = LogisticRegression(C=C, max_iter=2000, random_state=random_state)
    head.fit(X_train, y_train)

    train_acc = float(accuracy_score(y_train, head.predict(X_train)))
    test_acc = float(accuracy_score(y_test, head.predict(X_test)))
    report = classification_report(
        y_test,
        head.predict(X_test),
        target_names=dataset.class_names,
        digits=3,
        zero_division=0,
    )
    if verbose:
        print(f"train accuracy: {train_acc:.3f}")
        print(f"test accuracy:  {test_acc:.3f}")
        print(report)

    classifier = TransferClassifier(
        head=head,
        class_names=list(dataset.class_names),
        feature_dim=int(features.shape[1]),
        extractor_name=getattr(extractor, "model_name", "unknown"),
    )
    result = ClassifierResult(train_accuracy=train_acc, test_accuracy=test_acc, report=report)
    return classifier, result


def evaluate_classifier(
    classifier: TransferClassifier,
    extractor,
    dataset: ImageFolderDataset,
) -> ClassifierResult:
    """Evaluate ``classifier`` on ``dataset`` (no train/test split)."""
    features, labels = _extract_all(extractor, dataset)
    preds = classifier.head.predict(features)
    acc = float(accuracy_score(labels, preds))
    report = classification_report(
        labels,
        preds,
        target_names=classifier.class_names,
        digits=3,
        zero_division=0,
    )
    return ClassifierResult(train_accuracy=float("nan"), test_accuracy=acc, report=report)
