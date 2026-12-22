"""TensorFlow/Keras CNN — the production model path for real MRI data.

This module is OPTIONAL: TensorFlow and OpenCV are not required for the
core pipeline or the synthetic demo. Install them with
`pip install -r requirements-optional.txt`, then use build_cnn() with
preprocessed images shaped (height, width, 1). OpenCV is the intended
loader/preprocessor at scale in that path (cv2.imread + CLAHE), while the
core pipeline's numpy/Pillow preprocessing produces identical-shaped
inputs, so the two paths are interchangeable at the model boundary.
"""
from __future__ import annotations

try:
    import tensorflow as tf
except ImportError:  # optional dependency
    tf = None

try:
    import cv2  # noqa: F401  (optional; used by load_image_cv2 below)
except ImportError:
    cv2 = None


def _require_tf():
    if tf is None:
        raise ImportError(
            "TensorFlow is not installed. Run "
            "`pip install -r requirements-optional.txt` to use the CNN path.")


def build_cnn(input_shape: tuple[int, int, int] = (128, 128, 1),
              num_classes: int = 4, learning_rate: float = 1e-3):
    """Small CNN for 4-class brain-tumor MRI classification
    (glioma / meningioma / notumor / pituitary)."""
    _require_tf()
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ], name="brain_tumor_mri_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_image_cv2(path: str, size: int = 128):
    """Load + CLAHE-equalize one image with OpenCV (optional path)."""
    if cv2 is None:
        raise ImportError(
            "OpenCV is not installed. Run "
            "`pip install -r requirements-optional.txt` to use this loader.")
    import numpy as np

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    img = cv2.resize(img, (size, size))
    img = cv2.createCLAHE(clipLimit=2.0).apply(img)
    return (img.astype(np.float32) / 255.0)[..., None]
