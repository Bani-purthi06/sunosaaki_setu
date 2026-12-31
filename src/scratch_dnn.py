"""
Deep Neural Network implemented from scratch using NumPy only.
No PyTorch, TensorFlow, Keras, JAX, or scikit-learn MLPClassifier.
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from src.scratch_optimizers import Optimizer, Adam


class ScratchDNN:
    """Configurable Multi-Layer Perceptron implemented in pure NumPy."""

    def __init__(
        self,
        layer_dims: list[int],
        activation: str = "relu",
        output_activation: str = "softmax",
        init_method: str = "he",
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        dropout_rate: float = 0.0,
        seed: int = 42,
    ):
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must have at least input and output dimensions.")
        self.layer_dims = list(layer_dims)
        self.num_layers = len(layer_dims) - 1
        self.activation = activation.lower()
        self.output_activation = output_activation.lower()
        self.init_method = init_method.lower()
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.dropout_rate = float(dropout_rate)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }
        self._init_weights()

    def _init_weights(self) -> None:
        self.params.clear()
        for l in range(1, self.num_layers + 1):
            n_in = self.layer_dims[l - 1]
            n_out = self.layer_dims[l]
            if self.init_method == "random":
                scale = 0.01
            elif self.init_method == "xavier":
                scale = np.sqrt(1.0 / n_in)
            elif self.init_method == "he":
                scale = np.sqrt(2.0 / n_in)
            else:
                raise ValueError(f"Unknown init_method: {self.init_method}")

            self.params[f"W{l}"] = self.rng.normal(0.0, scale, size=(n_in, n_out))
            self.params[f"b{l}"] = np.zeros((1, n_out), dtype=np.float64)

    def get_weights_copy(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def set_weights(self, weights: dict[str, np.ndarray]) -> None:
        self.params = {k: v.copy() for k, v in weights.items()}

    # ------------------------------------------------------------------
    # Activations & derivatives
    # ------------------------------------------------------------------
    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shift)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _activate(self, z: np.ndarray, kind: str) -> np.ndarray:
        if kind == "sigmoid":
            return self._sigmoid(z)
        if kind == "tanh":
            return np.tanh(z)
        if kind == "relu":
            return np.maximum(0.0, z)
        if kind == "leaky_relu":
            return np.where(z > 0.0, z, 0.01 * z)
        if kind == "softmax":
            return self._softmax(z)
        raise ValueError(f"Unknown activation: {kind}")

    def _activate_derivative(self, z: np.ndarray, a: np.ndarray, kind: str) -> np.ndarray:
        if kind == "sigmoid":
            return a * (1.0 - a)
        if kind == "tanh":
            return 1.0 - a ** 2
        if kind == "relu":
            return (z > 0.0).astype(np.float64)
        if kind == "leaky_relu":
            return np.where(z > 0.0, 1.0, 0.01)
        raise ValueError(f"Derivative not implemented for: {kind}")

    # ------------------------------------------------------------------
    # Forward & Backward
    # ------------------------------------------------------------------
    def forward(self, X: np.ndarray, training: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
        cache: dict[str, Any] = {"A0": X}
        A = X
        for l in range(1, self.num_layers + 1):
            W = self.params[f"W{l}"]
            b = self.params[f"b{l}"]
            Z = A @ W + b
            act_kind = self.output_activation if l == self.num_layers else self.activation
            activated = self._activate(Z, act_kind)
            A = activated

            if training and l < self.num_layers and self.dropout_rate > 0.0:
                keep_prob = 1.0 - self.dropout_rate
                mask = (self.rng.random(A.shape) < keep_prob).astype(np.float64) / keep_prob
                A = A * mask
                cache[f"D{l}"] = mask

            cache[f"Z{l}"] = Z
            cache[f"A_unmasked{l}"] = activated
            cache[f"A{l}"] = A
        return A, cache

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        m = y_true.shape[0]
        eps = 1e-12
        y_pred_c = np.clip(y_pred, eps, 1.0 - eps)

        if self.output_activation == "softmax":
            ce_loss = -np.sum(y_true * np.log(y_pred_c)) / m
        else:
            ce_loss = -np.sum(
                y_true * np.log(y_pred_c) + (1.0 - y_true) * np.log(1.0 - y_pred_c)
            ) / m

        reg_loss = 0.0
        for l in range(1, self.num_layers + 1):
            W = self.params[f"W{l}"]
            if self.l1_lambda > 0.0:
                reg_loss += (self.l1_lambda / m) * np.sum(np.abs(W))
            if self.l2_lambda > 0.0:
                reg_loss += (self.l2_lambda / (2.0 * m)) * np.sum(W ** 2)

        return float(ce_loss + reg_loss)

    def backward(self, y_true: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        m = y_true.shape[0]
        grads: dict[str, np.ndarray] = {}

        A_L = cache[f"A{self.num_layers}"]
        # For softmax + categorical CE or sigmoid + binary CE, dZ_L simplifies cleanly
        dZ = (A_L - y_true) / m

        for l in range(self.num_layers, 0, -1):
            A_prev = cache[f"A{l - 1}"]
            W = self.params[f"W{l}"]

            dW = A_prev.T @ dZ
            if self.l1_lambda > 0.0:
                dW += (self.l1_lambda / m) * np.sign(W)
            if self.l2_lambda > 0.0:
                dW += (self.l2_lambda / m) * W

            db = np.sum(dZ, axis=0, keepdims=True)
            grads[f"W{l}"] = dW
            grads[f"b{l}"] = db

            if l > 1:
                dA_prev = dZ @ W.T
                if f"D{l - 1}" in cache:
                    dA_prev = dA_prev * cache[f"D{l - 1}"]
                Z_prev = cache[f"Z{l - 1}"]
                A_prev_act = cache[f"A_unmasked{l - 1}"]
                dZ = dA_prev * self._activate_derivative(Z_prev, A_prev_act, self.activation)

        return grads

    # ------------------------------------------------------------------
    # Training & Prediction
    # ------------------------------------------------------------------
    @staticmethod
    def _to_one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
        if y.ndim == 2:
            return y
        oh = np.zeros((y.shape[0], num_classes), dtype=np.float64)
        oh[np.arange(y.shape[0]), y.astype(int)] = 1.0
        return oh

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        optimizer: Optimizer | None = None,
        epochs: int = 100,
        batch_size: int = 32,
        early_stopping: bool = False,
        patience: int = 10,
        min_delta: float = 1e-4,
        verbose: bool = False,
    ) -> dict[str, list[float]]:
        if optimizer is None:
            optimizer = Adam(lr=0.001)

        num_classes = self.layer_dims[-1]
        y_train_oh = (
            self._to_one_hot(y_train, num_classes)
            if self.output_activation == "softmax"
            else y_train.reshape(-1, 1)
        )
        y_val_oh = None
        if X_val is not None and y_val is not None:
            y_val_oh = (
                self._to_one_hot(y_val, num_classes)
                if self.output_activation == "softmax"
                else y_val.reshape(-1, 1)
            )

        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best_val_loss = float("inf")
        best_weights = None
        wait = 0
        n_samples = X_train.shape[0]
        eff_batch = max(1, min(batch_size, n_samples))

        for epoch in range(1, epochs + 1):
            perm = self.rng.permutation(n_samples)
            X_shuf = X_train[perm]
            y_shuf = y_train_oh[perm]

            for start in range(0, n_samples, eff_batch):
                end = start + eff_batch
                X_b = X_shuf[start:end]
                y_b = y_shuf[start:end]
                _, cache = self.forward(X_b, training=True)
                grads = self.backward(y_b, cache)
                optimizer.step(self.params, grads)

            # Evaluate epoch metrics
            train_probs, _ = self.forward(X_train, training=False)
            train_loss = self.compute_loss(y_train_oh, train_probs)
            train_acc = float(np.mean(self.predict(X_train) == y_train))
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)

            if X_val is not None and y_val_oh is not None:
                val_probs, _ = self.forward(X_val, training=False)
                val_loss = self.compute_loss(y_val_oh, val_probs)
                val_acc = float(np.mean(self.predict(X_val) == y_val))
                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)

                if early_stopping:
                    if val_loss < best_val_loss - min_delta:
                        best_val_loss = val_loss
                        best_weights = copy.deepcopy(self.params)
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            if verbose:
                                print(f"Early stopping at epoch {epoch}")
                            break

            if verbose and (epoch % 20 == 0 or epoch == 1):
                msg = f"Epoch {epoch:3d}/{epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f}"
                if X_val is not None:
                    msg += f" | val_loss={self.history['val_loss'][-1]:.4f} val_acc={self.history['val_acc'][-1]:.4f}"
                print(msg)

        if early_stopping and best_weights is not None:
            self.params = best_weights

        return self.history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(X, training=False)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if self.output_activation == "softmax":
            return np.argmax(probs, axis=1)
        return (probs.ravel() >= 0.5).astype(int)
