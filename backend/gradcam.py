"""Custom Grad-CAM implementation for the cervical screening CNN.

Produces a coarse localisation map of the regions that most influenced the
predicted class. Works with any Keras functional model whose deepest rank-4
activation (EfficientNetB0's ``top_activation`` map) is reachable, including
the nested base model used in ``model.py``.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
import tensorflow as tf

EPSILON = 1e-8


def _deepest_feature_map(model: tf.keras.Model):
    """Return the last rank-4 activation tensor in the model graph."""
    candidates = []

    def collect(layers):
        for layer in layers:
            sublayers = getattr(layer, "layers", None)
            if sublayers is not None:
                collect(sublayers)
                continue
            try:
                out = layer.output
            except (AttributeError, RuntimeError):
                continue
            if out is not None and len(out.shape) == 4:
                candidates.append(out)

    collect(model.layers)
    if not candidates:
        raise ValueError("No 4D feature map found; Grad-CAM needs a convolutional activation.")
    return candidates[-1]


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    pred_index: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute a normalised (0-1) Grad-CAM heatmap for the predicted class.

    The base EfficientNet is nested as a submodel; Keras 3 cannot slice into a
    nested graph, so gradients are taken through the base feature extractor and
    the classification head is applied inside the same tape.
    """
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    base = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model)), None)

    if base is not None:
        head_layers = model.layers[model.layers.index(base) + 1 :]
        feature = _deepest_feature_map(base)
        feature_extractor = tf.keras.Model(base.inputs, [feature, base.output])
        with tf.GradientTape() as tape:
            conv_out, head_input = feature_extractor(img_tensor, training=False)
            logits = head_input
            for layer in head_layers:
                if isinstance(layer, tf.keras.layers.Dropout):
                    logits = layer(logits, training=False)
                else:
                    logits = layer(logits)
            if pred_index is None:
                pred_index = int(tf.argmax(logits[0]))
            class_channel = logits[:, pred_index]
    else:
        feature = _deepest_feature_map(model)
        grad_model = tf.keras.Model(model.inputs, [feature, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_tensor, training=False)
            if pred_index is None:
                pred_index = int(tf.argmax(preds[0]))
            class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_out)
    if grads is None:
        raise RuntimeError("Grad-CAM gradients could not be computed for this model.")

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv = conv_out[0]
    heatmap = tf.reduce_sum(conv * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    peak = tf.reduce_max(heatmap)
    heatmap = heatmap / (peak + EPSILON)
    return heatmap.numpy(), int(pred_index)


def apply_colormap(heatmap: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Resize a heatmap to the image and colour it with the JET colormap (RGB)."""
    height, width = image_shape
    resized = cv2.resize(np.asarray(heatmap, dtype=np.float32), (width, height))
    scaled = np.uint8(np.clip(resized, 0.0, 1.0) * 255)
    colormap_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    return cv2.cvtColor(colormap_bgr, cv2.COLOR_BGR2RGB)


def overlay_heatmap(
    image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4
) -> np.ndarray:
    """Blend the colour-mapped heatmap over the original RGB image."""
    colormap = apply_colormap(heatmap, image_rgb.shape[:2]).astype(np.float32)
    original = image_rgb.astype(np.float32)
    blended = np.clip(colormap * alpha + original, 0, 255).astype(np.uint8)
    return blended


def encode_jpeg_data_url(image_rgb: np.ndarray, quality: int = 85) -> str:
    """Encode an RGB array as a ``data:image/jpeg;base64,...`` URL."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def _region_name(cx: float, cy: float) -> str:
    column = "left" if cx < 0.4 else "right" if cx > 0.6 else "central"
    row = "upper" if cy < 0.4 else "lower" if cy > 0.6 else "middle"
    if column == "central" and row == "middle":
        return "centre"
    if column == "central":
        return f"{row} centre"
    if row == "middle":
        return f"{column} side"
    return f"{row}-{column}"


def describe_heatmap(heatmap: np.ndarray) -> dict:
    """Summarise where Grad-CAM activation concentrates, for text explanations."""
    grid = np.asarray(heatmap, dtype=np.float32)
    peak = float(grid.max())
    coverage = 0.0
    cx = cy = 0.5
    if peak > 0:
        mask = (grid / peak) >= 0.6
        coverage = float(mask.mean())
        if mask.any():
            ys, xs = np.nonzero(mask)
            cy = float(ys.mean() + 0.5) / grid.shape[0]
            cx = float(xs.mean() + 0.5) / grid.shape[1]
    region = _region_name(cx, cy)
    coverage_pct = int(round(coverage * 100))
    return {
        "region": region,
        "coverage": round(coverage, 3),
        "centroid": [round(cx, 3), round(cy, 3)],
        "summary": (
            f"Grad-CAM activation is concentrated in the {region} of the frame and "
            f"covers about {coverage_pct}% of the image at 60% or more of peak intensity."
        ),
    }
