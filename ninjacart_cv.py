"""Ninjacart Fresh-Produce Computer Vision Classification Pipeline (Stages 1-4)."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
LOG_DIR = BASE_DIR / "logs"
MODEL_DIR = BASE_DIR / "models"
RESULTS_PATH = BASE_DIR / "results_summary.json"

CLASSES: List[str] = ["indian market", "onion", "potato", "tomato"]
DEFAULT_IMG_SIZE: Tuple[int, int] = (160, 160)
BATCH_SIZE: int = 32
SEED: int = 42


def scan_dataset_counts(data_dir: Path = DATA_DIR) -> Dict[str, Dict[str, int]]:
    """Programmatically verify folder structure and count images per class for train and test."""
    counts: Dict[str, Dict[str, int]] = {}
    for split in ("train", "test"):
        split_dir = Path(data_dir) / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing expected dataset split folder: {split_dir}")
        split_counts: Dict[str, int] = {}
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            files = [f for f in cls_dir.iterdir() if f.is_file()]
            split_counts[cls_dir.name] = len(files)
        split_counts["TOTAL"] = sum(split_counts.values())
        counts[split] = split_counts
    return counts


def collect_image_metadata(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collect filepath, class label, width, height, and color mode for every image."""
    records = []
    for split in ("train", "test"):
        split_dir = Path(data_dir) / split
        for cls_name in CLASSES:
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            for img_path in sorted(p for p in cls_dir.iterdir() if p.is_file()):
                with Image.open(img_path) as im:
                    width, height = im.size
                    mode = im.mode
                records.append(
                    {
                        "split": split,
                        "class_name": cls_name,
                        "label": CLASSES.index(cls_name),
                        "filepath": str(img_path),
                        "width": width,
                        "height": height,
                        "mode": mode,
                    }
                )
    return pd.DataFrame(records)


def load_resized_rgb_arrays(
    meta_df: pd.DataFrame, img_size: Tuple[int, int] = DEFAULT_IMG_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    """Load images as square RGB arrays rescaled to [0, 1] alongside integer labels."""
    n = len(meta_df)
    images = np.empty((n, img_size[0], img_size[1], 3), dtype=np.float32)
    labels = meta_df["label"].to_numpy(dtype=np.int32)
    for idx, fpath in enumerate(meta_df["filepath"].tolist()):
        with Image.open(fpath) as im:
            rgb = im.convert("RGB").resize((img_size[1], img_size[0]), Image.Resampling.BILINEAR)
            images[idx] = np.asarray(rgb, dtype=np.float32) / 255.0
    return images, labels


def prepare_splits(
    meta_df: pd.DataFrame,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    val_ratio: float = 0.20,
    seed: int = SEED,
):
    """Create reproducible 80/20 train/val splits and keep test folder untouched."""
    from tensorflow import keras

    train_df = meta_df[meta_df["split"] == "train"].reset_index(drop=True)
    test_df = meta_df[meta_df["split"] == "test"].reset_index(drop=True)

    tr_idx, val_idx = train_test_split(
        np.arange(len(train_df)),
        test_size=val_ratio,
        stratify=train_df["label"].to_numpy(),
        random_state=seed,
    )

    x_train, y_train_idx = load_resized_rgb_arrays(train_df.iloc[tr_idx], img_size)
    x_val, y_val_idx = load_resized_rgb_arrays(train_df.iloc[val_idx], img_size)
    x_test, y_test_idx = load_resized_rgb_arrays(test_df, img_size)

    y_train = keras.utils.to_categorical(y_train_idx, num_classes=len(CLASSES))
    y_val = keras.utils.to_categorical(y_val_idx, num_classes=len(CLASSES))
    y_test = keras.utils.to_categorical(y_test_idx, num_classes=len(CLASSES))

    return (x_train, y_train, y_train_idx), (x_val, y_val, y_val_idx), (x_test, y_test, y_test_idx), test_df


def build_baseline_cnn(
    input_shape: Tuple[int, int, int] = (*DEFAULT_IMG_SIZE, 3),
    num_classes: int = len(CLASSES),
):
    """Define baseline 4-class CNN classifier from scratch without regularization."""
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="baseline_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_regularized_cnn(
    input_shape: Tuple[int, int, int] = (*DEFAULT_IMG_SIZE, 3),
    num_classes: int = len(CLASSES),
):
    """Define improved CNN adding Data Augmentation, BatchNormalization, and Dropout."""
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.30),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.40),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="regularized_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _get_imagenet_preprocess_layer(backbone_name: str):
    """Map [0, 1] RGB inputs into the exact scale expected by each ImageNet backbone."""
    from tensorflow import keras
    from tensorflow.keras import layers

    name = backbone_name.lower()
    if name == "mobilenet":
        # [0, 1] -> [-1, 1]
        return layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")
    if name not in ("vgg19", "resnet50"):
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    @keras.utils.register_keras_serializable(package="ninjacart")
    class ImageNetPreprocess(layers.Layer):
        def __init__(self, target_backbone: str, **kwargs):
            super().__init__(**kwargs)
            self.target_backbone = target_backbone

        def call(self, inputs):
            scaled_255 = inputs * 255.0
            if self.target_backbone == "vgg19":
                return keras.applications.vgg19.preprocess_input(scaled_255)
            return keras.applications.resnet50.preprocess_input(scaled_255)

        def get_config(self):
            cfg = super().get_config()
            cfg["target_backbone"] = self.target_backbone
            return cfg

    return ImageNetPreprocess(name, name=f"{name}_preprocess")


def build_transfer_model(
    backbone_name: str,
    input_shape: Tuple[int, int, int] = (*DEFAULT_IMG_SIZE, 3),
    num_classes: int = len(CLASSES),
    weights: Optional[str] = "imagenet",
    learning_rate: float = 1e-3,
):
    """Build transfer-learning classifier on top of VGG19, ResNet50, or MobileNet."""
    from tensorflow import keras
    from tensorflow.keras import layers

    key = backbone_name.lower()
    if key == "vgg19":
        base = keras.applications.VGG19(include_top=False, weights=weights, input_shape=input_shape)
    elif key == "resnet50":
        base = keras.applications.ResNet50(include_top=False, weights=weights, input_shape=input_shape)
    elif key == "mobilenet":
        base = keras.applications.MobileNet(include_top=False, weights=weights, input_shape=input_shape)
    else:
        raise ValueError(f"Unsupported backbone '{backbone_name}'. Choose VGG19, ResNet50, or MobileNet.")

    base.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.10)(x)
    x = _get_imagenet_preprocess_layer(key)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name=f"transfer_{key}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def make_callbacks(
    model_name: str,
    log_dir: Path = LOG_DIR,
    model_dir: Path = MODEL_DIR,
    patience: int = 4,
):
    """Create EarlyStopping, ModelCheckpoint, and TensorBoard callbacks consistently."""
    from tensorflow import keras

    log_subdir = Path(log_dir) / model_name
    log_subdir.mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(model_dir) / f"{model_name}.keras"

    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=0,
        ),
        keras.callbacks.TensorBoard(
            log_dir=str(log_subdir),
            histogram_freq=0,
        ),
    ]


def save_eda_plots(meta_df: pd.DataFrame) -> None:
    """Save sample grid, train/test class distribution, and image dimensions charts."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # 1. Sample grid: 4 rows (classes) x 3 columns (images with original dimensions)
    fig, axes = plt.subplots(4, 3, figsize=(11, 12))
    train_df = meta_df[meta_df["split"] == "train"]
    for row_idx, cls_name in enumerate(CLASSES):
        sub = train_df[train_df["class_name"] == cls_name].sample(3, random_state=SEED)
        for col_idx, (_, rec) in enumerate(sub.iterrows()):
            ax = axes[row_idx, col_idx]
            with Image.open(rec["filepath"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"{cls_name.title()} ({rec['width']}x{rec['height']})", fontsize=9.5)
            ax.axis("off")
    plt.suptitle("Ninjacart Sample Images Across All 4 Classes (Raw Dimensions)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(IMG_DIR / "sample_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Class distribution: Train vs Test
    counts_df = (
        meta_df.groupby(["split", "class_name"])
        .size()
        .reset_index(name="count")
    )
    counts_df["class_name"] = pd.Categorical(counts_df["class_name"], categories=CLASSES, ordered=True)
    counts_df = counts_df.sort_values(["split", "class_name"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(
        data=counts_df[counts_df["split"] == "train"],
        x="class_name",
        y="count",
        ax=axes[0],
        color="#2563eb",
    )
    axes[0].set_title("Training Set Class Distribution (Total = 3,135)", fontweight="bold")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Image Count")
    for c in axes[0].containers:
        axes[0].bar_label(c, fontsize=9)

    sns.barplot(
        data=counts_df[counts_df["split"] == "test"],
        x="class_name",
        y="count",
        ax=axes[1],
        color="#16a34a",
    )
    axes[1].set_title("Test Set Class Distribution (Total = 351)", fontweight="bold")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Image Count")
    for c in axes[1].containers:
        axes[1].bar_label(c, fontsize=9)

    plt.tight_layout()
    fig.savefig(IMG_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Non-uniform image dimensions distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.scatterplot(
        data=train_df.sample(min(1500, len(train_df)), random_state=SEED),
        x="width",
        y="height",
        hue="class_name",
        alpha=0.55,
        s=25,
        ax=axes[0],
    )
    axes[0].set_title("Raw Image Dimensions (Width vs Height, Train Sample)", fontweight="bold")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")

    train_long = train_df.melt(id_vars="class_name", value_vars=["width", "height"], var_name="Dimension", value_name="Pixels")
    sns.boxplot(data=train_long[train_long["Pixels"] <= 2000], x="class_name", y="Pixels", hue="Dimension", ax=axes[1])
    axes[1].set_title("Width & Height Spread by Class (<= 2000 px)", fontweight="bold")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Pixels")

    plt.tight_layout()
    fig.savefig(IMG_DIR / "image_dimensions_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_history_pair(histories: Dict[str, Dict[str, List[float]]], filename: str, suptitle: str) -> None:
    """Plot accuracy and loss curves for one or more models."""
    n = len(histories)
    fig, axes = plt.subplots(n, 2, figsize=(12, 4.2 * n), squeeze=False)
    for row_idx, (label, hist) in enumerate(histories.items()):
        ax_acc, ax_loss = axes[row_idx]
        epochs = range(1, len(hist["accuracy"]) + 1)
        ax_acc.plot(epochs, hist["accuracy"], label="Train Accuracy", linewidth=2)
        ax_acc.plot(epochs, hist["val_accuracy"], label="Val Accuracy", linewidth=2)
        ax_acc.set_title(f"{label} — Accuracy", fontweight="bold")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.legend()

        ax_loss.plot(epochs, hist["loss"], label="Train Loss", linewidth=2)
        ax_loss.plot(epochs, hist["val_loss"], label="Val Loss", linewidth=2)
        ax_loss.set_title(f"{label} — Loss", fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Categorical Crossentropy")
        ax_loss.legend()

    plt.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(IMG_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_evaluation_plots(
    histories: Dict[str, Dict[str, List[float]]],
    cm_dict: Dict[str, np.ndarray],
    summary_rows: List[Dict[str, object]],
    x_test: np.ndarray,
    y_test_idx: np.ndarray,
    best_model_name: str,
    best_probs: np.ndarray,
) -> None:
    """Save training curves, confusion matrices, benchmark chart, and sample predictions."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Scratch CNNs: Baseline vs Regularized curves
    scratch_keys = [k for k in ("Baseline CNN", "Regularized CNN") if k in histories]
    if scratch_keys:
        _plot_history_pair(
            {k: histories[k] for k in scratch_keys},
            "baseline_vs_regularized_curves.png",
            "Overfitting Check: Baseline CNN vs. Regularized CNN (Augmentation + BN + Dropout)",
        )

    # 2. Transfer Learning curves
    tl_keys = [k for k in ("VGG19", "ResNet50", "MobileNet") if k in histories]
    if tl_keys:
        _plot_history_pair(
            {k: histories[k] for k in tl_keys},
            "transfer_learning_curves.png",
            "Transfer Learning Training & Validation Curves (ImageNet Backbones)",
        )

    # 3. Confusion matrices across all trained models
    n_models = len(cm_dict)
    cols = 3
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.4 * rows))
    axes_flat = np.array(axes).reshape(-1)
    short_labels = ["Market", "Onion", "Potato", "Tomato"]
    for idx, (name, cm) in enumerate(cm_dict.items()):
        ax = axes_flat[idx]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_labels,
            yticklabels=short_labels,
            ax=ax,
        )
        acc = next(r["test_accuracy"] for r in summary_rows if r["model"] == name)
        ax.set_title(f"{name}\nTest Acc: {acc*100:.2f}%", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].axis("off")
    plt.suptitle("Confusion Matrices on Held-Out Test Set (351 Images)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(IMG_DIR / "confusion_matrices_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Benchmark bar comparison
    bench_df = pd.DataFrame(summary_rows)
    bench_long = bench_df.melt(
        id_vars="model",
        value_vars=["train_accuracy", "val_accuracy", "test_accuracy"],
        var_name="Split",
        value_name="Accuracy",
    )
    bench_long["Accuracy (%)"] = bench_long["Accuracy"] * 100.0
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=bench_long, x="model", y="Accuracy (%)", hue="Split", ax=ax)
    ax.set_title("Model Benchmark Across Train, Validation, and Test Splits", fontweight="bold")
    ax.set_ylim(0, 108)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8)
    plt.tight_layout()
    fig.savefig(IMG_DIR / "model_benchmark_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Random unseen test predictions using best model
    rng = np.random.default_rng(SEED)
    sample_indices = rng.choice(len(x_test), size=min(12, len(x_test)), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
    for ax, idx in zip(axes.flat, sample_indices):
        true_lbl = CLASSES[int(y_test_idx[idx])]
        pred_id = int(np.argmax(best_probs[idx]))
        pred_lbl = CLASSES[pred_id]
        conf = float(best_probs[idx][pred_id]) * 100.0
        color = "#15803d" if true_lbl == pred_lbl else "#b91c1c"
        ax.imshow(np.clip(x_test[idx], 0.0, 1.0))
        ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl} ({conf:.1f}%)", color=color, fontsize=9)
        ax.axis("off")
    plt.suptitle(f"Best Model ({best_model_name}) — Sample Predictions on Unseen Test Images", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(IMG_DIR / "best_model_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(data_dir: Path = DATA_DIR) -> Dict[str, object]:
    """Execute full Ninjacart CV pipeline (Stages 1-4) and persist results & visuals."""
    import tensorflow as tf
    from tensorflow import keras

    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    # Stage 1: Programmatic counts & metadata
    counts = scan_dataset_counts(data_dir)
    print("Dataset Counts:", json.dumps(counts, indent=2))
    meta_df = collect_image_metadata(data_dir)

    # Stage 2: EDA & Train/Val/Test split with 160x160 resizing + [0, 1] rescaling
    save_eda_plots(meta_df)
    (x_train, y_train, y_train_idx), (x_val, y_val, y_val_idx), (x_test, y_test, y_test_idx), _ = prepare_splits(meta_df)
    print(f"Prepared shapes -> Train: {x_train.shape}, Val: {x_val.shape}, Test: {x_test.shape}")

    histories: Dict[str, Dict[str, List[float]]] = {}
    cm_dict: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, object]] = []
    test_probs_map: Dict[str, np.ndarray] = {}

    def record_eval(name: str, model, hist_dict: Dict[str, List[float]]):
        tr_probs = model.predict(x_train, batch_size=BATCH_SIZE, verbose=0)
        val_probs = model.predict(x_val, batch_size=BATCH_SIZE, verbose=0)
        te_probs = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)

        tr_acc = float(accuracy_score(y_train_idx, np.argmax(tr_probs, axis=1)))
        val_acc = float(accuracy_score(y_val_idx, np.argmax(val_probs, axis=1)))
        te_acc = float(accuracy_score(y_test_idx, np.argmax(te_probs, axis=1)))
        cm = confusion_matrix(y_test_idx, np.argmax(te_probs, axis=1))
        report = classification_report(y_test_idx, np.argmax(te_probs, axis=1), target_names=CLASSES, output_dict=True)

        histories[name] = hist_dict
        cm_dict[name] = cm
        test_probs_map[name] = te_probs
        summary_rows.append(
            {
                "model": name,
                "epochs_ran": len(hist_dict["accuracy"]),
                "params": int(model.count_params()),
                "train_accuracy": round(tr_acc, 4),
                "val_accuracy": round(val_acc, 4),
                "test_accuracy": round(te_acc, 4),
                "overfit_gap": round(tr_acc - val_acc, 4),
                "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            }
        )
        print(
            f"[{name}] Train Acc: {tr_acc:.4f} | Val Acc: {val_acc:.4f} | "
            f"Test Acc: {te_acc:.4f} | Macro F1: {report['macro avg']['f1-score']:.4f}"
        )

    # Stage 3.1 & 3.2: Baseline CNN (fixed 12 epochs + TensorBoard & Checkpoint)
    print("\n--- Training Model 1: Baseline CNN (from scratch) ---")
    baseline = build_baseline_cnn()
    base_cbs = [
        keras.callbacks.ModelCheckpoint(str(MODEL_DIR / "baseline_cnn.keras"), monitor="val_accuracy", save_best_only=True),
        keras.callbacks.TensorBoard(log_dir=str(LOG_DIR / "baseline_cnn")),
    ]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    h_base = baseline.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=12, batch_size=BATCH_SIZE, callbacks=base_cbs, verbose=2,
    )
    record_eval("Baseline CNN", baseline, h_base.history)

    # Stage 3.3 & 3.4: Regularized CNN (Augmentation + BN + Dropout + all 3 callbacks)
    print("\n--- Training Model 2: Regularized CNN (Augmentation + BN + Dropout) ---")
    reg_cnn = build_regularized_cnn()
    h_reg = reg_cnn.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=20, batch_size=BATCH_SIZE, callbacks=make_callbacks("regularized_cnn", patience=5), verbose=2,
    )
    record_eval("Regularized CNN", reg_cnn, h_reg.history)

    # Stage 3.5: Pretrained Transfer Learning Backbones (VGG19, ResNet50, MobileNet)
    for display_name in ("MobileNet", "ResNet50", "VGG19"):
        print(f"\n--- Training Transfer Model: {display_name} ---")
        t_model, base = build_transfer_model(display_name, learning_rate=1e-3)
        h1 = t_model.fit(
            x_train, y_train, validation_data=(x_val, y_val),
            epochs=10, batch_size=BATCH_SIZE,
            callbacks=make_callbacks(f"{display_name.lower()}_head", patience=3),
            verbose=2,
        )

        # Fine-tune top block of pretrained base with lower learning rate
        base.trainable = True
        for layer in base.layers[:-15]:
            layer.trainable = False
        t_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2 = t_model.fit(
            x_train, y_train, validation_data=(x_val, y_val),
            epochs=6, batch_size=BATCH_SIZE,
            callbacks=make_callbacks(f"{display_name.lower()}_finetuned", patience=3),
            verbose=2,
        )

        combined_hist = {
            k: h1.history[k] + h2.history[k]
            for k in ("accuracy", "val_accuracy", "loss", "val_loss")
        }
        record_eval(display_name, t_model, combined_hist)

    # Stage 4: Rank models, pick best, visualize metrics and random test predictions
    best_row = max(summary_rows, key=lambda r: r["test_accuracy"])
    best_name = str(best_row["model"])
    save_evaluation_plots(
        histories=histories,
        cm_dict=cm_dict,
        summary_rows=summary_rows,
        x_test=x_test,
        y_test_idx=y_test_idx,
        best_model_name=best_name,
        best_probs=test_probs_map[best_name],
    )

    best_report = classification_report(
        y_test_idx,
        np.argmax(test_probs_map[best_name], axis=1),
        target_names=CLASSES,
        output_dict=True,
    )

    summary = {
        "counts": counts,
        "img_size": list(DEFAULT_IMG_SIZE),
        "split_sizes": {"train": int(len(x_train)), "val": int(len(x_val)), "test": int(len(x_test))},
        "models": summary_rows,
        "best_model": best_name,
        "best_model_test_report": best_report,
        "confusion_matrices": {k: v.tolist() for k, v in cm_dict.items()},
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBest model: {best_name} (Test Accuracy: {best_row['test_accuracy']*100:.2f}%)")
    return summary


if __name__ == "__main__":
    run_pipeline()
