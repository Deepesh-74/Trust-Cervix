"""EfficientNetB0 architecture and two-phase transfer-learning logic.

Usage (from the repository root, after placing a dataset in ``data/``):
    from backend.utils import prepare_dataset
    from backend.model import train_model
    train_ds, val_ds, test_ds, classes = prepare_dataset('data/labels.csv', 'data/images/')
    model = train_model(train_ds, val_ds, test_ds, 'models/cervical_model.h5',
                        num_classes=len(classes), class_names=classes)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import tensorflow as tf

from .utils import IMG_SIZE, SEED

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "cervical_model.h5"
DEFAULT_CLASSES = ["Normal", "LSIL", "HSIL", "Carcinoma"]
ARCHITECTURE = "EfficientNetB0"


def build_model(
    num_classes: int,
    img_size: tuple[int, int] = IMG_SIZE,
    weights: str | None = None,
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    compile: bool = True,
    normalize_features: bool = False,
) -> tf.keras.Model:
    """Build EfficientNetB0 with a classification head.

    ``weights="imagenet"`` enables transfer learning; if the weights cannot be
    fetched (offline machine) the model silently falls back to random init.
    Inputs are float images in 0-255; EfficientNet's built-in preprocessing
    layer normalises them inside the graph, so Grad-CAM works end to end.
    ``normalize_features`` adds layer normalisation after global pooling, used
    only by the demo model to keep its random outputs image-dependent.
    """
    inputs = tf.keras.Input(shape=(*img_size, 3), name="image")
    try:
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights=weights, input_shape=(*img_size, 3)
        )
    except Exception as exc:  # network failure while fetching ImageNet weights
        if weights is None:
            raise
        logger.warning("Could not load '%s' weights (%s); using random init.", weights, exc)
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights=None, input_shape=(*img_size, 3)
        )

    base.trainable = False
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    if normalize_features:
        x = tf.keras.layers.LayerNormalization(epsilon=1e-9, name="feature_norm")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name="cervical_efficientnetb0")

    if compile:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
    return model


def build_demo_model(
    num_classes: int = len(DEFAULT_CLASSES), img_size: tuple[int, int] = IMG_SIZE
) -> tf.keras.Model:
    """Deterministic random-init model used when no trained ``.h5`` is present.

    Keeps the API, Grad-CAM and the whole UI pipeline working offline; outputs
    are clearly flagged as demonstration mode in every response. Untrained
    EfficientNet activations decay to ~1e-5, which would make a plain softmax
    uniform for every image, so the demo head standardises the pooled features
    to keep outputs deterministic but image-dependent.
    """
    tf.keras.utils.set_random_seed(SEED)
    return build_model(
        num_classes,
        img_size=img_size,
        weights=None,
        compile=False,
        normalize_features=True,
    )


def _find_base_model(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("No nested EfficientNet base model found.")


def train_model(
    train_ds,
    val_ds,
    test_ds=None,
    save_path: str | Path = DEFAULT_MODEL_PATH,
    num_classes: int | None = None,
    class_names: list[str] | None = None,
    epochs: int = 20,
    fine_tune_epochs: int = 10,
    learning_rate: float = 1e-3,
    fine_tune_learning_rate: float = 1e-5,
    fine_tune_fraction: float = 0.3,
    pretrained: bool = True,
    img_size: tuple[int, int] = IMG_SIZE,
) -> tf.keras.Model:
    """Train in two phases: frozen head first, then fine-tune the top of the base.

    Saves the model as ``.h5`` plus ``<name>.classes.json`` (class names and
    input size) and ``<name>.metrics.json`` (test metrics).
    """
    if num_classes is None:
        num_classes = len(class_names) if class_names else len(DEFAULT_CLASSES)

    model = build_model(
        num_classes,
        img_size=img_size,
        weights="imagenet" if pretrained else None,
        compile=False,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
        ),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    logger.info("Phase 1: training the classification head (up to %d epochs).", epochs)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    base = _find_base_model(model)
    base.trainable = True
    unfreeze_from = int(len(base.layers) * (1 - fine_tune_fraction))
    for index, layer in enumerate(base.layers):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = index >= unfreeze_from

    model.compile(
        optimizer=tf.keras.optimizers.Adam(fine_tune_learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    logger.info(
        "Phase 2: fine-tuning the top %d%% of %s (up to %d epochs).",
        int(fine_tune_fraction * 100),
        ARCHITECTURE,
        fine_tune_epochs,
    )
    model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs, callbacks=callbacks)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if test_ds is not None:
        test_metrics = model.evaluate(test_ds, return_dict=True)
        logger.info("Test metrics: %s", {k: round(float(v), 4) for k, v in test_metrics.items()})
        save_path.with_suffix(".metrics.json").write_text(
            json.dumps({k: float(v) for k, v in test_metrics.items()}, indent=2),
            encoding="utf-8",
        )

    model.save(save_path)
    classes = list(class_names) if class_names else [f"Class {i}" for i in range(num_classes)]
    save_path.with_suffix(".classes.json").write_text(
        json.dumps(
            {"classes": classes, "img_size": list(img_size), "architecture": ARCHITECTURE},
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved model to %s", save_path)
    return model


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> tuple[tf.keras.Model, list[str]]:
    """Load a trained ``.h5`` model and its class names sidecar (if present)."""
    path = Path(path)
    model = tf.keras.models.load_model(path, compile=False)
    num_outputs = int(model.output_shape[-1])

    sidecar = path.with_suffix(".classes.json")
    classes: list[str] = []
    if sidecar.exists():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            classes = list(meta.get("classes", []))
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not parse %s; using generic class names.", sidecar)
    if len(classes) != num_outputs:
        classes = [f"Class {i}" for i in range(num_outputs)]
    return model, classes
