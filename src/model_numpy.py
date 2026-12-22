"""Feature-based multiclass classifier trainable with numpy only.

Softmax (multinomial logistic) regression: full-batch gradient descent,
L2 regularization, feature standardization fitted on the training split
only. This is the runnable-anywhere baseline; see model_tf.py for the
TensorFlow/Keras CNN used on the real Kaggle MRI data.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


class SoftmaxRegressionNumpy:
    def __init__(self, lr: float = 0.2, epochs: int = 600, l2: float = 1e-3,
                 seed: int = 42):
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegressionNumpy":
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, y)
        n, n_features = X.shape
        n_classes = len(self.classes_)
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        Xs = (X - self.mean_) / self.std_
        one_hot = np.eye(n_classes)[y_idx]

        rng = np.random.default_rng(self.seed)
        self.weights = rng.normal(0, 0.01, (n_features, n_classes))
        self.bias = np.zeros(n_classes)
        for epoch in range(self.epochs):
            probs = _softmax(Xs @ self.weights + self.bias)
            err = (probs - one_hot) / n
            self.weights -= self.lr * (Xs.T @ err + self.l2 * self.weights)
            self.bias -= self.lr * err.sum(axis=0)
            if epoch % 100 == 0 or epoch == self.epochs - 1:
                loss = -np.mean(np.log(probs[np.arange(n), y_idx] + 1e-12))
                self.loss_history.append(float(loss))
        logger.info("Softmax regression trained: final loss %.4f",
                    self.loss_history[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model is not fitted yet")
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        return _softmax(Xs @ self.weights + self.bias)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
