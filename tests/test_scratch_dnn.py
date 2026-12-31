"""Unit tests for NumPy-only ScratchDNN and scratch_optimizers."""
import copy

import numpy as np
import pytest

from src.scratch_dnn import ScratchDNN
from src.scratch_optimizers import (
    Adam,
    BatchGD,
    MiniBatchGD,
    MomentumGD,
    RMSProp,
    SGD,
    build_optimizer,
)


def test_forward_and_predict_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 10))
    dnn = ScratchDNN([10, 16, 8, 3], activation="relu", init_method="he", seed=0)
    probs = dnn.predict_proba(X)
    preds = dnn.predict(X)
    assert probs.shape == (20, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert preds.shape == (20,)
    assert set(preds).issubset({0, 1, 2})


@pytest.mark.parametrize("activation", ["sigmoid", "tanh", "relu", "leaky_relu"])
@pytest.mark.parametrize("init_method", ["random", "xavier", "he"])
def test_activations_and_inits(activation, init_method):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(16, 6))
    y = rng.integers(0, 3, size=16)
    dnn = ScratchDNN([6, 8, 3], activation=activation, init_method=init_method, seed=1)
    hist = dnn.fit(X, y, epochs=5, batch_size=8)
    assert len(hist["train_loss"]) == 5
    assert np.isfinite(hist["train_loss"][-1])


def test_numerical_gradient_check():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(5, 4))
    y = np.array([0, 1, 2, 0, 1])
    dnn = ScratchDNN([4, 5, 3], activation="tanh", init_method="xavier", l2_lambda=0.01, seed=42)
    y_oh = dnn._to_one_hot(y, 3)

    _, cache = dnn.forward(X, training=False)
    grads = dnn.backward(y_oh, cache)

    eps = 1e-6
    W1 = dnn.params["W1"]
    num_grad = np.zeros_like(W1)
    for i in range(W1.shape[0]):
        for j in range(W1.shape[1]):
            orig = W1[i, j]
            W1[i, j] = orig + eps
            p_plus, _ = dnn.forward(X, training=False)
            l_plus = dnn.compute_loss(y_oh, p_plus)

            W1[i, j] = orig - eps
            p_minus, _ = dnn.forward(X, training=False)
            l_minus = dnn.compute_loss(y_oh, p_minus)

            W1[i, j] = orig
            num_grad[i, j] = (l_plus - l_minus) / (2 * eps)

    rel_err = np.linalg.norm(grads["W1"] - num_grad) / (np.linalg.norm(grads["W1"]) + np.linalg.norm(num_grad) + 1e-8)
    assert rel_err < 1e-5


def test_dropout_gradient_uses_pre_dropout_activation():
    rng = np.random.default_rng(23)
    X = rng.normal(size=(4, 3))
    y = np.array([0, 1, 2, 1])
    dnn = ScratchDNN(
        [3, 5, 3],
        activation="tanh",
        init_method="xavier",
        dropout_rate=0.4,
        seed=23,
    )
    y_oh = dnn._to_one_hot(y, 3)
    initial_rng_state = copy.deepcopy(dnn.rng.bit_generator.state)
    _, cache = dnn.forward(X, training=True)
    grads = dnn.backward(y_oh, cache)

    eps = 1e-6
    numeric = np.zeros_like(dnn.params["W1"])
    for i in range(numeric.shape[0]):
        for j in range(numeric.shape[1]):
            original = dnn.params["W1"][i, j]
            dnn.params["W1"][i, j] = original + eps
            dnn.rng.bit_generator.state = copy.deepcopy(initial_rng_state)
            plus, _ = dnn.forward(X, training=True)
            loss_plus = dnn.compute_loss(y_oh, plus)

            dnn.params["W1"][i, j] = original - eps
            dnn.rng.bit_generator.state = copy.deepcopy(initial_rng_state)
            minus, _ = dnn.forward(X, training=True)
            loss_minus = dnn.compute_loss(y_oh, minus)

            dnn.params["W1"][i, j] = original
            numeric[i, j] = (loss_plus - loss_minus) / (2 * eps)

    relative_error = np.linalg.norm(grads["W1"] - numeric) / (
        np.linalg.norm(grads["W1"]) + np.linalg.norm(numeric) + 1e-8
    )
    assert relative_error < 1e-5


@pytest.mark.parametrize("opt_name", ["batch", "sgd", "minibatch", "momentum", "rmsprop", "adam"])
def test_all_optimizers_reduce_loss(opt_name):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 6))
    y = (X[:, 0] > 0).astype(int)
    dnn = ScratchDNN([6, 8, 2], activation="relu", init_method="he", seed=7)
    opt = build_optimizer(opt_name, lr=0.05)
    hist = dnn.fit(X, y, optimizer=opt, epochs=15, batch_size=10 if opt_name != "sgd" else 1)
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert opt.num_updates > 0


def test_regularization_and_early_stopping():
    rng = np.random.default_rng(9)
    X_tr = rng.normal(size=(40, 8))
    y_tr = rng.integers(0, 3, size=40)
    X_va = rng.normal(size=(15, 8))
    y_va = rng.integers(0, 3, size=15)

    dnn = ScratchDNN([8, 16, 3], l1_lambda=1e-3, l2_lambda=1e-2, dropout_rate=0.3, seed=9)
    hist = dnn.fit(X_tr, y_tr, X_va, y_va, epochs=50, batch_size=16, early_stopping=True, patience=5)
    assert 1 <= len(hist["train_loss"]) <= 50
