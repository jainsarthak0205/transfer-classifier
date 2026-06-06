"""End-to-end demo: generate shapes, fine-tune ResNet18 head, evaluate."""

from __future__ import annotations

from pathlib import Path

from transfer_classifier import (
    ImageFolderDataset,
    ResNetFeatureExtractor,
    generate_synthetic_dataset,
    train_classifier,
)


def main() -> None:
    root = Path("demo_data")
    if not root.exists():
        print("generating synthetic shapes dataset...")
        generate_synthetic_dataset(root, n_per_class=30, random_state=0)
    dataset = ImageFolderDataset.from_directory(root)
    print(f"dataset: {len(dataset)} images across {len(dataset.class_names)} classes")

    extractor = ResNetFeatureExtractor(model_name="resnet18")
    classifier, result = train_classifier(extractor, dataset, C=1.0, random_state=0, verbose=True)
    classifier.save("classifier.pkl")
    print(f"\nsaved classifier.pkl (test_accuracy={result.test_accuracy:.3f})")


if __name__ == "__main__":
    main()
