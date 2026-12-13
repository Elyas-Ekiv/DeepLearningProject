#!/usr/bin/env python3
"""Train Custom CNN and VGG16 on the New Plant Diseases Dataset.

Works on Kaggle (auto-discovers /kaggle/input) or locally when DATA_DIR /
--data-dir points at a folder that contains `train/` and `valid/`.

Example (subset smoke run on CPU):
  python scripts/train.py --data-dir data/plant --epochs-cnn 2 --epochs-vgg 1 \\
      --epochs-ft 1 --max-per-class 30 --batch-size 16

Full run (GPU recommended, e.g. Kaggle):
  python scripts/train.py --epochs-cnn 20 --epochs-vgg 10 --epochs-ft 10
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow import keras
from tensorflow.keras import layers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        default=os.environ.get("DATA_DIR", ""),
        help="Root that contains train/ and valid/ (optional on Kaggle).",
    )
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-cnn", type=int, default=20)
    p.add_argument("--epochs-vgg", type=int, default=10)
    p.add_argument("--epochs-ft", type=int, default=10)
    p.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="If >0, cap images per class in train/ and valid/ (subset run).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default=str(REPO_ROOT / "outputs"))
    p.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    p.add_argument(
        "--skip-vgg",
        action="store_true",
        help="Train only the custom CNN (faster smoke test).",
    )
    return p.parse_args()


def find_dirs(data_dir: str) -> tuple[str, str]:
    candidates = []
    if data_dir:
        candidates.append(Path(data_dir))
    candidates.extend(
        [
            REPO_ROOT / "data" / "plant",
            REPO_ROOT / "data" / "New Plant Diseases Dataset(Augmented)" / "New Plant Diseases Dataset(Augmented)",
            REPO_ROOT / "data",
            Path("data/plant"),
            Path("data"),
        ]
    )
    for root in candidates:
        train = root / "train"
        valid = root / "valid"
        if train.is_dir() and valid.is_dir():
            return str(train), str(valid)

    kaggle_train = glob.glob("/kaggle/input/**/train", recursive=True)
    kaggle_valid = glob.glob("/kaggle/input/**/valid", recursive=True)
    if kaggle_train and kaggle_valid:
        return kaggle_train[0], kaggle_valid[0]

    raise FileNotFoundError(
        "Could not find train/ and valid/ folders. "
        "Pass --data-dir or set DATA_DIR, or run on Kaggle with the dataset attached. "
        "See scripts/download_dataset.py."
    )


def maybe_subset(src: Path, dst: Path, max_per_class: int, seed: int) -> Path:
    """Copy at most max_per_class images per class into dst. Returns dst."""
    if max_per_class <= 0:
        return src
    rng = np.random.default_rng(seed)
    if dst.exists():
        shutil.rmtree(dst)
    for class_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        files = sorted(
            f
            for f in class_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if len(files) > max_per_class:
            idx = rng.choice(len(files), size=max_per_class, replace=False)
            files = [files[i] for i in sorted(idx)]
        out = dst / class_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, out / f.name)
    return dst


def get_callbacks(out_dir: Path, name: str):
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2
        ),
        keras.callbacks.ModelCheckpoint(
            str(out_dir / f"{name}.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]


def plot_history(history: dict, name: str, out_dir: Path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["accuracy"], label="train")
    ax[0].plot(history["val_accuracy"], label="validation")
    ax[0].set_title(f"{name} – accuracy")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(history["loss"], label="train")
    ax[1].plot(history["val_loss"], label="validation")
    ax[1].set_title(f"{name} – loss")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_history.png", dpi=150)
    plt.close()


def evaluate(model, ds, name, train_time, class_names, out_dir: Path):
    loss, _ = model.evaluate(ds, verbose=0)
    y_true = np.concatenate([y.numpy() for _, y in ds])
    y_pred = np.argmax(model.predict(ds, verbose=0), axis=1)

    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )
    print(report)
    (out_dir / f"{name}_classification_report.txt").write_text(
        report, encoding="utf-8"
    )

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm, cmap="Blues", xticklabels=class_names, yticklabels=class_names
    )
    plt.title(f"{name} – confusion matrix (test set)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=150)
    plt.close()

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (macro)": p,
        "Recall (macro)": r,
        "F1-score (macro)": f1,
        "Test loss": float(loss),
        "Training time (min)": train_time / 60,
        "Parameters": int(model.count_params()),
    }


def build_cnn(img_size: int, num_classes: int):
    def conv_block(filters):
        return [
            layers.Conv2D(filters, 3, padding="same"),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(),
        ]

    return keras.Sequential(
        [keras.Input(shape=(img_size, img_size, 3))]
        + conv_block(32)
        + conv_block(64)
        + conv_block(128)
        + conv_block(256)
        + conv_block(256)
        + [
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="custom_cnn",
    )


def build_vgg(img_size: int, num_classes: int):
    base = keras.applications.VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False
    model = keras.Sequential(
        [
            keras.Input(shape=(img_size, img_size, 3)),
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="vgg16",
    )
    return model, base


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)
    out_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("TensorFlow:", tf.__version__, "| devices:", tf.config.list_physical_devices())

    train_dir, test_dir = find_dirs(args.data_dir)
    print("TRAIN_DIR:", train_dir)
    print("TEST_DIR:", test_dir)

    if args.max_per_class > 0:
        subset_root = out_dir / "subset_data"
        train_dir = str(
            maybe_subset(
                Path(train_dir),
                subset_root / "train",
                args.max_per_class,
                args.seed,
            )
        )
        test_dir = str(
            maybe_subset(
                Path(test_dir),
                subset_root / "valid",
                max(1, args.max_per_class // 3),
                args.seed + 1,
            )
        )
        print("Using subset:", train_dir, test_dir)

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.1,
        subset="training",
        seed=args.seed,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.1,
        subset="validation",
        seed=args.seed,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
    )
    test_ds = keras.utils.image_dataset_from_directory(
        test_dir,
        shuffle=False,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print("Number of classes:", num_classes)
    with open(out_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomBrightness(0.1),
        ]
    )

    def cnn_preprocess(x):
        return x / 255.0

    vgg_preprocess = keras.applications.vgg16.preprocess_input

    def prepare(ds, preprocess, augment=False):
        if augment:
            ds = ds.map(
                lambda x, y: (data_augmentation(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        ds = ds.map(
            lambda x, y: (preprocess(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        return ds.prefetch(tf.data.AUTOTUNE)

    # --- Custom CNN ---
    cnn = build_cnn(args.img_size, num_classes)
    cnn.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    cnn.summary()
    t0 = time.time()
    cnn_hist = cnn.fit(
        prepare(train_ds, cnn_preprocess, augment=True),
        validation_data=prepare(val_ds, cnn_preprocess),
        epochs=args.epochs_cnn,
        callbacks=get_callbacks(out_dir, "custom_cnn"),
    )
    cnn_time = time.time() - t0
    plot_history(cnn_hist.history, "custom_cnn", out_dir)
    # Prefer checkpoint if present; otherwise current weights (EarlyStopping restore)
    ckpt = out_dir / "custom_cnn.keras"
    if ckpt.exists():
        cnn = keras.models.load_model(ckpt)
    cnn_results = evaluate(
        cnn, prepare(test_ds, cnn_preprocess), "custom_cnn", cnn_time, class_names, out_dir
    )
    cnn.save(out_dir / "custom_cnn.keras")

    results = [cnn_results]

    if not args.skip_vgg:
        vgg, base = build_vgg(args.img_size, num_classes)
        vgg.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        vgg.summary()
        vgg_train = prepare(train_ds, vgg_preprocess, augment=True)
        vgg_val = prepare(val_ds, vgg_preprocess)

        t0 = time.time()
        h1 = vgg.fit(
            vgg_train,
            validation_data=vgg_val,
            epochs=args.epochs_vgg,
            callbacks=get_callbacks(out_dir, "vgg16"),
        )
        base.trainable = True
        for layer in base.layers:
            layer.trainable = layer.name.startswith("block5")
        vgg.compile(
            optimizer=keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2 = vgg.fit(
            vgg_train,
            validation_data=vgg_val,
            epochs=args.epochs_ft,
            callbacks=get_callbacks(out_dir, "vgg16"),
        )
        vgg_time = time.time() - t0
        vgg_history = {
            k: h1.history[k] + h2.history[k]
            for k in ["accuracy", "val_accuracy", "loss", "val_loss"]
        }
        plot_history(vgg_history, "vgg16", out_dir)
        ckpt = out_dir / "vgg16.keras"
        if ckpt.exists():
            vgg = keras.models.load_model(ckpt)
        vgg_results = evaluate(
            vgg, prepare(test_ds, vgg_preprocess), "vgg16", vgg_time, class_names, out_dir
        )
        vgg.save(out_dir / "vgg16.keras")
        results.append(vgg_results)

    comparison = pd.DataFrame(results).set_index("Model").T
    comparison.to_csv(out_dir / "comparison.csv")
    print(comparison.round(4))

    metrics = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]
    available = [m for m in metrics if m in comparison.index]
    if available:
        comparison.loc[available].astype(float).plot(
            kind="bar", figsize=(9, 4), ylim=(0, 1), rot=0
        )
        plt.title("Custom CNN vs VGG16 (test set)")
        plt.tight_layout()
        plt.savefig(out_dir / "comparison.png", dpi=150)
        plt.close()
        best = comparison.loc["F1-score (macro)"].astype(float).idxmax()
        print("Best model by macro F1-score:", best)

    # Copy artifacts for the Gradio app
    for name in ("custom_cnn.keras", "vgg16.keras", "class_names.json"):
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, models_dir / name)
            print("Copied", src, "->", models_dir / name)

    # Publish non-weight plots/metrics into results/ for the report
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "comparison.csv",
        "comparison.png",
        "custom_cnn_history.png",
        "vgg16_history.png",
        "custom_cnn_confusion_matrix.png",
        "vgg16_confusion_matrix.png",
        "custom_cnn_classification_report.txt",
        "vgg16_classification_report.txt",
    ):
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, results_dir / name)
    print("Done. Outputs in", out_dir.resolve())
    print("Report artifacts also copied to", results_dir.resolve())


if __name__ == "__main__":
    main()
