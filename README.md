# transfer-classifier

> **Train an image classifier on your own data in seconds, not hours.**

Drop your images into folders (one folder per class), point this tool
at the root, and it trains a classifier on top of a pretrained ResNet
backbone. No fine-tuning of the backbone, no GPU required — just
high-quality CNN features plus a fast scikit-learn head.

## How it works

```
images ──► ResNet18 (frozen, ImageNet-pretrained)  ──► 512-d features
                                                          │
                                                          ▼
                                            LogisticRegression head
                                                          │
                                                          ▼
                                                    class label
```

Forwarding through the backbone once per image gets you very strong
features without any of the cost of fine-tuning. A linear classifier
on top is enough to beat a from-scratch CNN on small datasets, and it
trains in seconds.

## Install

```bash
pip install -r requirements.txt        # torch + torchvision + sklearn
pip install -r requirements-dev.txt    # + pytest
```

The first time you run training the ResNet18 weights (~45 MB) are
downloaded from torchvision and cached under
`~/.cache/torch/hub/checkpoints/`.

## Quick start

Generate a tiny synthetic shapes dataset and train on it:

```bash
python -m transfer_classifier demo-dataset --out demo_data
python -m transfer_classifier train --dataset demo_data --out classifier.pkl
```

Then classify an image:

```bash
python -m transfer_classifier predict --model classifier.pkl demo_data/circle/circle_000.png
# -> demo_data/circle/circle_000.png: circle  (confidence=0.9982)
```

Or use it on your own dataset:

```
my_photos/
├── cats/
│   ├── img_001.jpg
│   └── ...
├── dogs/
│   └── ...
└── birds/
    └── ...
```

```bash
python -m transfer_classifier train --dataset my_photos --out my_model.pkl
python -m transfer_classifier predict --model my_model.pkl any_photo.jpg
```

JSON output for downstream tooling:

```bash
python -m transfer_classifier predict --model my_model.pkl --json my.jpg
# -> {"image": "my.jpg", "label": "cats", "confidence": 0.9876}
```

## Useful flags

| Flag           | Default       | Notes                                                |
| -------------- | ------------- | ---------------------------------------------------- |
| `--backbone`   | `resnet18`    | `resnet18` / `resnet34` / `resnet50`                 |
| `--C`          | `1.0`         | Inverse L2 regularization on the head                |
| `--test-size`  | `0.25`        | Held-out fraction (stratified when possible)         |
| `--seed`       | `0`           | Random seed                                          |
| `--dataset`    | `demo_data`   | Path to your ImageFolder directory                   |
| `--demo`       | off           | Auto-generate the synthetic shapes set if missing    |
| `--out`        | `classifier.pkl` | Where to save the trained classifier             |

## Python API

```python
from transfer_classifier import (
    ImageFolderDataset,
    ResNetFeatureExtractor,
    train_classifier,
)

dataset = ImageFolderDataset.from_directory("my_photos")
extractor = ResNetFeatureExtractor(model_name="resnet18")
classifier, result = train_classifier(extractor, dataset, verbose=True)
print(f"test accuracy: {result.test_accuracy:.3f}")
classifier.save("my_model.pkl")
```

Inference:

```python
from transfer_classifier import (
    ResNetFeatureExtractor,
    TransferClassifier,
    load_image_as_tensor,
)

classifier = TransferClassifier.load("my_model.pkl")
extractor = ResNetFeatureExtractor(model_name=classifier.extractor_name)
tensors = [load_image_as_tensor("img1.jpg"), load_image_as_tensor("img2.jpg")]
for label, confidence in classifier.predict_with_extractor(extractor, tensors):
    print(label, confidence)
```

## Why transfer learning is so effective here

A backbone trained on 1.2M ImageNet images has learned a general
visual hierarchy — edges, textures, shapes, parts, objects. For most
real-world image classification tasks you don't need to relearn that
hierarchy; you just need to teach a classifier which combination of
those features means "cat" vs "dog" in your dataset. That's exactly
what a logistic regression on top of frozen features does, and it works
shockingly well with very little data.

The two real downsides are: (1) if your domain is far from ImageNet
(medical scans, satellite, microscopy) the features may need adaptation,
and (2) frozen features can't be specialized — that's where actual
fine-tuning earns its compute.

## Tests

```bash
pytest
```

Tests use a deterministic fake extractor that produces class-correlated
embeddings without touching torchvision. The suite covers:

- Synthetic dataset generation (3 classes × N images each)
- ImageFolder loading + rejection of empty roots
- Training reaching > 0.8 accuracy on linearly-separable features
- Save → load → predict roundtrip preserving predictions
- `predict_with_extractor` returns valid labels + confidences
- Held-out evaluation via `evaluate_classifier`

## License

MIT — see [LICENSE](LICENSE).
