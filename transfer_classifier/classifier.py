"""Persistent classifier wrapping a feature extractor + sklearn head."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TransferClassifier:
    """Bundle a (fitted) sklearn classifier with class names + a feature dim.

    The feature extractor is *not* serialized — the consumer rebuilds it
    on load. This keeps the saved file small and avoids pickling
    torchvision modules.
    """

    head: object  # sklearn classifier with predict_proba
    class_names: list[str]
    feature_dim: int
    extractor_name: str = "resnet18"

    def predict_from_features(self, features: np.ndarray) -> list[str]:
        idx = self.head.predict(features)
        return [self.class_names[int(i)] for i in idx]

    def predict_proba_from_features(self, features: np.ndarray) -> np.ndarray:
        return np.asarray(self.head.predict_proba(features), dtype=float)

    def predict_with_extractor(self, extractor, images) -> list[tuple[str, float]]:
        feats = extractor.embed(images)
        proba = self.predict_proba_from_features(feats)
        out: list[tuple[str, float]] = []
        for row in proba:
            top = int(row.argmax())
            out.append((self.class_names[top], float(row[top])))
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "head": self.head,
                    "class_names": self.class_names,
                    "feature_dim": self.feature_dim,
                    "extractor_name": self.extractor_name,
                },
                f,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TransferClassifier":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        return cls(
            head=payload["head"],
            class_names=list(payload["class_names"]),
            feature_dim=int(payload["feature_dim"]),
            extractor_name=str(payload.get("extractor_name", "resnet18")),
        )
