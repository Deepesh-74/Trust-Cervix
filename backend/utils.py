"""Data preprocessing and strong augmentation pipeline.

Reads a ``labels.csv`` (image filename -> category), splits it into
train/validation/test fractions and builds ``tf.data`` pipelines that feed
images in the 0-255 range expected by EfficientNet's built-in preprocessing.

Example:
    from backend.utils import prepare_dataset
    train_ds, val_ds, test_ds, classes = prepare_dataset('data/labels.csv', 'data/images/')
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class DatasetSpec:
    """Parsed contents of a labels CSV."""

    classes: list[str]
    samples: list[tuple[str, int]]  # (filename, class index)


def _is_image_name(value: str) -> bool:
    return Path(value.strip().lower()).suffix in IMAGE_EXTENSIONS


def read_labels(labels_csv: str | Path) -> DatasetSpec:
    """Parse ``labels.csv`` into class names and (filename, class index) pairs.

    Accepts a header or headerless CSV with at least two columns; the filename
    and label columns are located by name when a header is present.
    """
    path = Path(labels_csv)
    if not path.exists():
        raise FileNotFoundError(
            f"Labels file not found at {path}. Place your dataset in data/ with "
            "an images/ folder and a labels.csv mapping image names to categories."
        )

    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"{path} is empty - expected at least a filename,label row.")

    header = None
    if not any(_is_image_name(cell) for cell in rows[0]):
        header = [cell.strip().lower() for cell in rows[0]]
        rows = rows[1:]
    if not rows:
        raise ValueError(f"{path} contains no data rows.")

    if header:
        file_idx, label_idx = 0, 1
        for idx, name in enumerate(header):
            if any(token in name for token in ("file", "image", "name")):
                file_idx = idx
                break
        for idx, name in enumerate(header):
            if any(token in name for token in ("label", "class", "category", "dx")):
                label_idx = idx
                break
    else:
        file_idx, label_idx = 0, 1

    if max(file_idx, label_idx) >= min(len(row) for row in rows):
        raise ValueError(
            f"{path}: the filename/label column index exceeds the widest row."
        )

    pairs: list[tuple[str, str]] = []
    for row in rows:
        name, label = row[file_idx].strip(), row[label_idx].strip()
        if not name or not label:
            continue
        pairs.append((name, label))

    if not pairs:
        raise ValueError(f"{path} produced no usable filename,label pairs.")

    classes = sorted({label for _, label in pairs})
    lookup = {name: idx for idx, name in enumerate(classes)}
    return DatasetSpec(
        classes=classes,
        samples=[(name, lookup[label]) for name, label in pairs],
    )


def build_augmenter() -> tf.keras.Sequential:
    """Strong-but-safe augmentations for cytology images.

    Every op keeps pixel values inside 0-255, the range EfficientNet's bundled
    rescaling/normalisation layer expects.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
            tf.keras.layers.RandomRotation(0.15, seed=SEED, fill_mode="reflect"),
            tf.keras.layers.RandomZoom(0.15, seed=SEED, fill_mode="reflect"),
            tf.keras.layers.RandomTranslation(0.1, 0.1, seed=SEED, fill_mode="reflect"),
            tf.keras.layers.RandomContrast(0.1, seed=SEED),
        ],
        name="augmenter",
    )


def _decode(path: str, label: tf.Tensor, img_size: tuple[int, int], num_classes: int) -> tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, img_size)
    image = tf.cast(image, tf.float32)
    label = tf.one_hot(label, num_classes)
    return image, label


def _make_dataset(
    filenames: list[str],
    targets: list[int],
    images_dir: Path,
    num_classes: int,
    img_size: tuple[int, int],
    batch_size: int,
    augment: bool,
) -> tf.data.Dataset:
    paths = [str(images_dir / name) for name in filenames]
    ds = tf.data.Dataset.from_tensor_slices((paths, tf.constant(targets, tf.int32)))
    ds = ds.map(
        lambda p, y: _decode(p, y, img_size, num_classes),
        num_parallel_calls=AUTOTUNE,
    )
    if augment:
        augmenter = build_augmenter()
        ds = ds.shuffle(min(len(filenames), 512), seed=SEED)
        ds = ds.batch(batch_size).map(
            lambda x, y: (augmenter(x, training=True), y), num_parallel_calls=AUTOTUNE
        )
    else:
        ds = ds.batch(batch_size)
    return ds.prefetch(AUTOTUNE)


def prepare_dataset(
    labels_csv: str | Path = "data/labels.csv",
    images_dir: str | Path = "data/images/",
    img_size: tuple[int, int] = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = SEED,
):
    """Split the dataset and build train/val/test ``tf.data`` pipelines.

    Returns ``(train_ds, val_ds, test_ds, classes)``.
    """
    spec = read_labels(labels_csv)
    if len(spec.classes) < 2:
        raise ValueError("At least two classes are required for classification.")

    images_dir = Path(images_dir)
    missing = [name for name, _ in spec.samples if not (images_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image(s) listed in {labels_csv} are missing from "
            f"{images_dir} (first few: {missing[:3]})."
        )

    filenames = [name for name, _ in spec.samples]
    targets = [target for _, target in spec.samples]
    smallest = min(targets.count(c) for c in spec.classes)
    stratify = targets if smallest >= 2 else None

    holdout = val_split + test_split
    train_x, hold_x, train_y, hold_y = train_test_split(
        filenames, targets, test_size=holdout, random_state=seed, stratify=stratify
    )
    if test_split > 0 and len(hold_x) >= 2:
        hold_strat = hold_y if min(hold_y.count(c) for c in spec.classes) >= 2 else None
        val_x, test_x, val_y, test_y = train_test_split(
            hold_x, hold_y, test_size=test_split / holdout, random_state=seed, stratify=hold_strat
        )
    else:
        val_x, val_y, test_x, test_y = hold_x, hold_y, [], []

    train_ds = _make_dataset(train_x, train_y, images_dir, len(spec.classes), img_size, batch_size, augment=True)
    val_ds = _make_dataset(val_x, val_y, images_dir, len(spec.classes), img_size, batch_size, augment=False)
    test_ds = _make_dataset(test_x, test_y, images_dir, len(spec.classes), img_size, batch_size, augment=False)
    return train_ds, val_ds, test_ds, spec.classes


def load_image_bytes(data: bytes, img_size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Decode uploaded image bytes into a ``(1, H, W, 3)`` float32 batch in 0-255."""
    import io

    with Image.open(io.BytesIO(data)) as image:
        image.verify()  # rejects truncated/corrupt files
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB").resize(img_size)
        array = np.asarray(image, dtype=np.float32)
    return array[np.newaxis, ...]
