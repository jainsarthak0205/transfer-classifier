"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .classifier import TransferClassifier
from .dataset import (
    ImageFolderDataset,
    generate_synthetic_dataset,
    load_image_as_tensor,
)
from .extractor import ResNetFeatureExtractor
from .training import train_classifier


def _cmd_demo_dataset(args: argparse.Namespace) -> int:
    root = Path(args.out)
    generate_synthetic_dataset(
        root,
        n_per_class=args.n_per_class,
        image_size=args.image_size,
        random_state=args.seed,
    )
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    print(f"wrote synthetic dataset to {root}")
    print(f"classes: {classes}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    root = Path(args.dataset)
    if not root.exists():
        if args.demo:
            print(f"dataset {root} not found; generating synthetic demo...")
            generate_synthetic_dataset(root, random_state=args.seed)
        else:
            print(f"dataset {root} not found; pass --demo to auto-generate one", file=sys.stderr)
            return 2
    dataset = ImageFolderDataset.from_directory(root)
    print(f"dataset: {len(dataset)} images across {len(dataset.class_names)} classes")
    extractor = ResNetFeatureExtractor(model_name=args.backbone)
    classifier, result = train_classifier(
        extractor, dataset, C=args.C, test_size=args.test_size, random_state=args.seed, verbose=True
    )
    out = Path(args.out)
    classifier.save(out)
    print(f"saved classifier to {out}  (test_accuracy={result.test_accuracy:.3f})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    classifier = TransferClassifier.load(args.model)
    extractor = ResNetFeatureExtractor(model_name=classifier.extractor_name)
    if not args.images:
        print("provide one or more image paths", file=sys.stderr)
        return 2
    tensors = [load_image_as_tensor(p) for p in args.images]
    results = classifier.predict_with_extractor(extractor, tensors)
    for path, (label, conf) in zip(args.images, results):
        if args.json:
            print(json.dumps({"image": path, "label": label, "confidence": round(conf, 4)}))
        else:
            print(f"{path}: {label}  (confidence={conf:.4f})")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    classifier = TransferClassifier.load(args.model)
    print(f"model:        {args.model}")
    print(f"backbone:     {classifier.extractor_name}")
    print(f"feature dim:  {classifier.feature_dim}")
    print(f"classes ({len(classifier.class_names)}):")
    for name in classifier.class_names:
        print(f"  - {name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transfer-classifier",
        description="Train an image classifier using a pretrained CNN as a feature extractor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo-dataset", help="generate a synthetic 3-class shapes dataset")
    p_demo.add_argument("--out", default="demo_data")
    p_demo.add_argument("--n-per-class", type=int, default=20)
    p_demo.add_argument("--image-size", type=int, default=96)
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.set_defaults(func=_cmd_demo_dataset)

    p_tr = sub.add_parser("train", help="train a classifier on an ImageFolder dataset")
    p_tr.add_argument("--dataset", default="demo_data")
    p_tr.add_argument("--demo", action="store_true", help="auto-generate the synthetic demo dataset if missing")
    p_tr.add_argument("--backbone", default="resnet18", help="resnet18 | resnet34 | resnet50")
    p_tr.add_argument("--C", type=float, default=1.0)
    p_tr.add_argument("--test-size", type=float, default=0.25)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--out", default="classifier.pkl")
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="classify one or more image files")
    p_pr.add_argument("--model", default="classifier.pkl")
    p_pr.add_argument("--json", action="store_true")
    p_pr.add_argument("images", nargs="*")
    p_pr.set_defaults(func=_cmd_predict)

    p_in = sub.add_parser("info", help="describe a saved classifier")
    p_in.add_argument("--model", default="classifier.pkl")
    p_in.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
