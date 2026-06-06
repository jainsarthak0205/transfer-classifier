"""Pretrained CNN feature extractor.

Wraps a torchvision backbone in eval/no-grad mode and exposes a single
``embed(images) -> numpy.ndarray`` method. The default backbone is
ResNet18, which downloads ~45 MB the first time it's used and produces
512-dimensional embeddings.

Keeping the API this narrow means callers (and tests) can easily swap
in a fake extractor — see ``tests/test_transfer.py``.
"""

from __future__ import annotations

import numpy as np


class ResNetFeatureExtractor:
    """Frozen-backbone image embedder.

    Parameters
    ----------
    model_name : {"resnet18", "resnet34", "resnet50"}
        Torchvision backbone to use.
    device : str | None
        ``"cuda"`` / ``"cpu"`` / ``None`` (CPU).
    pretrained : bool
        Whether to load ImageNet-pretrained weights. Set ``False`` if you
        want random features (mostly useful for tests).
    """

    def __init__(
        self,
        model_name: str = "resnet18",
        device: str | None = None,
        pretrained: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device or "cpu"
        self.pretrained = pretrained
        self._model = None
        self._torch_device = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from torchvision import models

        factories = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
            "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
        }
        if self.model_name not in factories:
            raise ValueError(f"unknown backbone {self.model_name!r}")
        factory, weights = factories[self.model_name]
        net = factory(weights=weights if self.pretrained else None)
        # drop the classification head; we want the 512/2048-d penultimate features
        import torch.nn as nn

        modules = list(net.children())[:-1]
        backbone = nn.Sequential(*modules)
        backbone.eval()
        self._torch_device = torch.device(self.device)
        backbone.to(self._torch_device)
        self._model = backbone

    @property
    def dimension(self) -> int:
        return {"resnet18": 512, "resnet34": 512, "resnet50": 2048}[self.model_name]

    def embed(self, images) -> np.ndarray:
        """Return an ``(N, dim)`` float32 embedding matrix.

        ``images`` is a torch tensor of shape ``(N, 3, H, W)`` (already
        normalized with ImageNet statistics) or a list of such tensors.
        """
        import torch

        self._load()
        if isinstance(images, list):
            batch = torch.stack(images)
        else:
            batch = images
        if batch.dim() == 3:
            batch = batch.unsqueeze(0)
        batch = batch.to(self._torch_device)
        with torch.no_grad():
            feats = self._model(batch).squeeze(-1).squeeze(-1)
        return feats.cpu().numpy().astype(np.float32)
