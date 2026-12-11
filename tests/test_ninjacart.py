"""Unit tests for the Ninjacart CV Classification pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from ninjacart_cv import (
    CLASSES,
    DEFAULT_IMG_SIZE,
    build_baseline_cnn,
    build_regularized_cnn,
    build_transfer_model,
    collect_image_metadata,
    load_resized_rgb_arrays,
    make_callbacks,
    scan_dataset_counts,
)


def _create_synthetic_dataset(tmp_path: Path) -> Path:
    for split, n in (("train", 4), ("test", 2)):
        for idx, cls in enumerate(CLASSES):
            cls_dir = tmp_path / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for j in range(n):
                mode = "P" if (idx == 0 and j == 0) else "RGB"
                im = Image.new("RGB", (60 + j * 10, 50 + idx * 5), color=(40 * idx, 100, 150))
                if mode == "P":
                    im = im.convert("P")
                im.save(cls_dir / f"img_{j}.png")
    return tmp_path


def test_scan_counts_and_metadata(tmp_path: Path):
    data_dir = _create_synthetic_dataset(tmp_path)
    counts = scan_dataset_counts(data_dir)
    assert counts["train"]["TOTAL"] == 16
    assert counts["test"]["TOTAL"] == 8

    meta = collect_image_metadata(data_dir)
    assert len(meta) == 24
    assert set(meta["class_name"]) == set(CLASSES)

    x, y = load_resized_rgb_arrays(meta[meta["split"] == "train"], img_size=(64, 64))
    assert x.shape == (16, 64, 64, 3)
    assert x.dtype == np.float32
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    assert len(y) == 16


def test_scratch_cnns_build_and_predict():
    for builder in (build_baseline_cnn, build_regularized_cnn):
        model = builder(input_shape=(*DEFAULT_IMG_SIZE, 3), num_classes=4)
        sample = np.zeros((2, *DEFAULT_IMG_SIZE, 3), dtype=np.float32)
        probs = model.predict(sample, verbose=0)
        assert probs.shape == (2, 4)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_transfer_models_build_without_weights_download():
    for name in ("MobileNet", "ResNet50", "VGG19"):
        model, base = build_transfer_model(name, input_shape=(*DEFAULT_IMG_SIZE, 3), num_classes=4, weights=None)
        assert not base.trainable
        sample = np.full((1, *DEFAULT_IMG_SIZE, 3), 0.5, dtype=np.float32)
        probs = model.predict(sample, verbose=0)
        assert probs.shape == (1, 4)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_callbacks_include_earlystopping_checkpoint_and_tensorboard(tmp_path: Path):
    cbs = make_callbacks("demo", log_dir=tmp_path / "logs", model_dir=tmp_path / "models")
    cb_names = [type(c).__name__ for c in cbs]
    assert cb_names == ["EarlyStopping", "ModelCheckpoint", "TensorBoard"]
