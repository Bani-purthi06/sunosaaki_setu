"""
Optimization algorithms implemented from scratch using NumPy only.
Supports: BatchGD, SGD, MiniBatchGD, MomentumGD, RMSProp, Adam.
"""
from __future__ import annotations

import numpy as np


class Optimizer:
    """Base class for scratch optimizers."""

    def __init__(self, lr: float = 0.01):
        self.lr = lr
        self.num_updates = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        self.num_updates = 0


class BatchGD(Optimizer):
    """Full-batch Gradient Descent."""

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.num_updates += 1
        for k in params:
            params[k] -= self.lr * grads[k]


class SGD(Optimizer):
    """Stochastic Gradient Descent (per-sample updates)."""

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.num_updates += 1
        for k in params:
            params[k] -= self.lr * grads[k]


class MiniBatchGD(Optimizer):
    """Mini-Batch Gradient Descent."""

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.num_updates += 1
        for k in params:
            params[k] -= self.lr * grads[k]


class MomentumGD(Optimizer):
    """Gradient Descent with Momentum."""

    def __init__(self, lr: float = 0.01, momentum: float = 0.9):
        super().__init__(lr=lr)
        self.momentum = momentum
        self.v: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        super().reset()
        self.v.clear()

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.num_updates += 1
        for k in params:
            if k not in self.v:
                self.v[k] = np.zeros_like(params[k])
            self.v[k] = self.momentum * self.v[k] + (1.0 - self.momentum) * grads[k]
            params[k] -= self.lr * self.v[k]


class RMSProp(Optimizer):
    """RMSProp optimizer."""

    def __init__(self, lr: float = 0.001, beta: float = 0.9, eps: float = 1e-8):
        super().__init__(lr=lr)
        self.beta = beta
        self.eps = eps
        self.s: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        super().reset()
        self.s.clear()

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.num_updates += 1
        for k in params:
            if k not in self.s:
                self.s[k] = np.zeros_like(params[k])
            self.s[k] = self.beta * self.s[k] + (1.0 - self.beta) * (grads[k] ** 2)
            params[k] -= self.lr * grads[k] / (np.sqrt(self.s[k]) + self.eps)


class Adam(Optimizer):
    """Adam optimizer with bias correction."""

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__(lr=lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        super().reset()
        self.m.clear()
        self.v.clear()

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.num_updates += 1
        t = self.num_updates
        for k in params:
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (grads[k] ** 2)
            m_hat = self.m[k] / (1.0 - self.beta1 ** t)
            v_hat = self.v[k] / (1.0 - self.beta2 ** t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def build_optimizer(name: str, lr: float = 0.01, momentum: float = 0.9) -> Optimizer:
    """Factory for creating an optimizer by name."""
    key = name.lower().strip()
    if key in ("batch", "batch_gd", "bgd"):
        return BatchGD(lr=lr)
    if key in ("sgd", "stochastic"):
        return SGD(lr=lr)
    if key in ("minibatch", "mini_batch", "mini_batch_gd", "mbgd"):
        return MiniBatchGD(lr=lr)
    if key in ("momentum", "momentum_gd"):
        return MomentumGD(lr=lr, momentum=momentum)
    if key in ("rmsprop",):
        return RMSProp(lr=lr)
    if key in ("adam",):
        return Adam(lr=lr)
    raise ValueError(f"Unknown optimizer: {name}")
