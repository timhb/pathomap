"""ridge equals sklearn's RidgeClassifier and knn equals a brute-force numpy reference, through the
Method records probe.cross_validate uses: the batched search (fit_predict) and the refit (fit)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.linear_model import RidgeClassifier

from pathomap import methods

RIDGE = methods.METHODS["ridge"]
KNN = methods.METHODS["knn"]


def _data(n: int, d: int, n_classes: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n) % n_classes
    rng.shuffle(y)
    x = rng.normal(size=(n, d)) * rng.uniform(0.2, 3, size=d) + 1.5 * np.eye(n_classes, d)[y]
    return x, y, rng.normal(size=(17, d)) * 2


def _link(decision: np.ndarray) -> np.ndarray:
    """probabilities from sklearn decision values: sigmoid of the single binary column, softmax otherwise."""
    if decision.ndim == 1:
        p = 1 / (1 + np.exp(-decision))
        return np.stack([1 - p, p], 1)
    e = np.exp(decision - decision.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@pytest.mark.parametrize("n,d", [(60, 12), (15, 40)], ids=["n>d", "n<d"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_ridge_equals_sklearn_ridge_classifier(n, d, n_classes):
    x, y, x_new = _data(n, d, n_classes, seed=n + d + n_classes)
    xt, yt, xt_new = torch.as_tensor(x), torch.as_tensor(y), torch.as_tensor(x_new)
    (searched,), _ = RIDGE.fit_predict([xt], [yt], [xt_new], n_classes)
    assert len(searched) == len(RIDGE.grid) == 7
    for alpha, proba in zip(RIDGE.grid, searched):
        oracle = RidgeClassifier(alpha=alpha, solver="cholesky").fit(x, y)
        model, _ = RIDGE.fit(xt, yt, alpha, n_classes)
        for points in (x, x_new):
            decision = (torch.as_tensor(points) @ model.W + model.b).numpy()
            expected = oracle.decision_function(points).reshape(len(points), -1)
            np.testing.assert_allclose(decision, expected, rtol=1e-8, atol=1e-10, err_msg=f"alpha={alpha}")
        np.testing.assert_allclose(proba.numpy(), _link(oracle.decision_function(x_new)), rtol=1e-8,
                                   err_msg=f"alpha={alpha}")
        np.testing.assert_array_equal(model.proba(xt_new).argmax(1).numpy(),
                                      np.searchsorted(oracle.classes_, oracle.predict(x_new)))


def knn_reference(x_train: np.ndarray, y_train: np.ndarray, x: np.ndarray, k: int, n_classes: int) -> np.ndarray:
    """Cosine similarity, the k most similar training rows (ties: lower row first), each voting with
    weight 1 / (training count of its class); proba = votes / total."""
    unit = x_train / np.linalg.norm(x_train, axis=1, keepdims=True)
    weight = 1 / np.bincount(y_train, minlength=n_classes)
    proba = np.zeros((len(x), n_classes))
    for i, q in enumerate(x / np.linalg.norm(x, axis=1, keepdims=True)):
        sim = np.array([q @ u for u in unit])
        nearest = np.lexsort((np.arange(len(unit)), -sim))[:k]
        proba[i] = np.bincount(y_train[nearest], weights=weight[y_train[nearest]], minlength=n_classes)
        proba[i] /= proba[i].sum()
    return proba


@pytest.mark.parametrize("n_classes", [2, 4])
def test_knn_equals_brute_force(n_classes):
    rng = np.random.default_rng(n_classes)
    n = 130
    y = np.minimum(rng.integers(0, n_classes + 2, size=n), n_classes - 1)  # unbalanced: the last class is common
    x = rng.normal(size=(n, 9)) + np.eye(n_classes, 9)[y]
    x_new = rng.normal(size=(40, 9))
    (searched,), _ = KNN.fit_predict([torch.as_tensor(x)], [torch.as_tensor(y)], [torch.as_tensor(x_new)], n_classes)
    for k, proba in zip(KNN.grid, searched):
        expected = knn_reference(x, y, x_new, min(k, n), n_classes)
        np.testing.assert_allclose(proba.numpy(), expected, rtol=1e-12, err_msg=f"k={k}")
        model, _ = KNN.fit(torch.as_tensor(x), torch.as_tensor(y), k, n_classes)
        np.testing.assert_allclose(model.proba(torch.as_tensor(x_new)).numpy(), expected, rtol=1e-12)
    assert KNN.grid[-1] < n, "the largest k is below n, so the cap at n is tested separately"


def test_knn_ties_go_to_the_lower_training_row():
    """Training rows on the coordinate axes give exact similarity ties (each is the query's coordinate)."""
    x = np.array([[3, 0, 0], [0, 2, 0], [5, 0, 0], [0, 0, 1], [0, 7, 0], [1, 0, 0]], dtype=np.float32)
    y = np.array([0, 1, 1, 0, 0, 1])
    query = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 1]], dtype=np.float32)
    model = methods.Neighbours.build(torch.as_tensor(x), torch.as_tensor(y), 2, 3)
    assert model.nearest(torch.as_tensor(query), 6).tolist() == [
        [0, 1, 2, 3, 4, 5],  # all equal: training order
        [0, 2, 5, 1, 4, 3],
        [1, 3, 4, 0, 2, 5],
    ]
    for k in range(1, 8):
        model = methods.Neighbours.build(torch.as_tensor(x), torch.as_tensor(y), 2, k)
        np.testing.assert_allclose(model.proba(torch.as_tensor(query)).numpy(),
                                   knn_reference(x.astype(float), y, query.astype(float), min(k, 6), 2), rtol=1e-6)


def test_knn_chunks_do_not_change_neighbours(monkeypatch):
    rng = np.random.default_rng(1)
    x, y, query = torch.as_tensor(rng.normal(size=(50, 6))), torch.as_tensor(rng.integers(0, 3, 50)), \
        torch.as_tensor(rng.normal(size=(23, 6)))
    whole = methods.Neighbours.build(x, y, 3, 7).proba(query)
    monkeypatch.setattr(methods, "KNN_CHUNK_ELEMENTS", 50 * 4)
    torch.testing.assert_close(methods.Neighbours.build(x, y, 3, 7).proba(query), whole, rtol=0, atol=0)

