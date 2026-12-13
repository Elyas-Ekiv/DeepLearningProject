#!/usr/bin/env python3
"""Download the New Plant Diseases Dataset for local / Dokploy training.

Preferred (official):
  1. pip install kaggle
  2. Place ~/.kaggle/kaggle.json (Kaggle → Account → Create API Token)
  3. python scripts/download_dataset.py --source kaggle

Fallback mirror (Hugging Face parquet → folder layout):
  pip install datasets huggingface_hub pillow
  python scripts/download_dataset.py --source hf --max-per-class 50

Output layout (image_dataset_from_directory compatible):
  data/plant/train/<class>/*.jpg
  data/plant/valid/<class>/*.jpg
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def download_kaggle(out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        "vipoooool/new-plant-diseases-dataset",
        "-p",
        str(out_root),
        "--unzip",
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)
    # Normalize to data/plant/{train,valid}
    plant = out_root / "plant"
    if plant.exists():
        shutil.rmtree(plant)
    plant.mkdir(parents=True)

    # Common extracted layouts from this Kaggle dataset
    candidates = list(out_root.rglob("train"))
    train_dir = None
    for c in candidates:
        if c.is_dir() and (c.parent / "valid").is_dir():
            train_dir = c
            break
    if train_dir is None:
        raise RuntimeError(
            "Downloaded archive but could not find train/ + valid/. "
            f"Inspect {out_root} and move folders manually."
        )
    shutil.copytree(train_dir, plant / "train")
    shutil.copytree(train_dir.parent / "valid", plant / "valid")
    print("Ready:", plant / "train", plant / "valid")


def download_hf(out_root: Path, max_per_class: int, seed: int):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install extras first: pip install datasets huggingface_hub pillow"
        ) from exc

    plant = out_root / "plant"
    if plant.exists():
        shutil.rmtree(plant)
    train_root = plant / "train"
    valid_root = plant / "valid"
    train_root.mkdir(parents=True)
    valid_root.mkdir(parents=True)

    print("Loading Hemg/new-plant-diseases-dataset from Hugging Face…")
    ds = load_dataset("Hemg/new-plant-diseases-dataset")
    # Expect train (+ maybe validation). Map 90/10 if only train exists.
    if "train" not in ds:
        raise RuntimeError(f"Unexpected splits: {list(ds.keys())}")

    label_names = ds["train"].features["label"].names
    counts = {name: 0 for name in label_names}

    def save_split(split_name: str, dest: Path, limit: int | None):
        split = ds[split_name]
        local_counts = {name: 0 for name in label_names}
        for i, row in enumerate(split):
            label = label_names[int(row["label"])]
            if limit and local_counts[label] >= limit:
                continue
            class_dir = dest / label
            class_dir.mkdir(parents=True, exist_ok=True)
            img = row["image"]
            path = class_dir / f"{split_name}_{i}.jpg"
            img.convert("RGB").save(path, quality=95)
            local_counts[label] += 1
            counts[label] += 1
        print(split_name, "saved counts (sample):", dict(list(local_counts.items())[:3]))

    # Use HF validation if present; else carve from train later via train.py split
    save_split("train", train_root, max_per_class if max_per_class > 0 else None)
    if "validation" in ds:
        save_split(
            "validation",
            valid_root,
            max(1, max_per_class // 3) if max_per_class > 0 else None,
        )
    elif "valid" in ds:
        save_split(
            "valid",
            valid_root,
            max(1, max_per_class // 3) if max_per_class > 0 else None,
        )
    else:
        # Duplicate a small held-out folder from train files for API compatibility
        print("No validation split in HF dataset; copying 10% of train classes to valid/")
        import random

        rng = random.Random(seed)
        for class_dir in sorted(train_root.iterdir()):
            files = sorted(class_dir.iterdir())
            rng.shuffle(files)
            n = max(1, len(files) // 10)
            dest = valid_root / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in files[:n]:
                shutil.move(str(f), dest / f.name)

    print("Ready:", train_root, valid_root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=("kaggle", "hf"), default="kaggle")
    p.add_argument("--out", default=str(REPO_ROOT / "data"))
    p.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="HF only: cap images written per class (0 = all).",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = Path(args.out)
    if args.source == "kaggle":
        if not (Path.home() / ".kaggle" / "kaggle.json").exists() and not os.environ.get(
            "KAGGLE_USERNAME"
        ):
            raise SystemExit(
                "Kaggle credentials missing. Put kaggle.json in ~/.kaggle/ "
                "or set KAGGLE_USERNAME / KAGGLE_KEY, then retry. "
                "Alternatively: python scripts/download_dataset.py --source hf"
            )
        download_kaggle(out)
    else:
        download_hf(out, args.max_per_class, args.seed)


if __name__ == "__main__":
    main()
