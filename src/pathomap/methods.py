"""Probe methods: the model probe.cross_validate fits inside its nested grouped CV, one record each.

Everything else about a run is shared by every method: selection, the outer and inner splits,
per-fold standardization, picking the hyperparameter on mean inner balanced accuracy, metrics and
outputs. A method only fits models on standardized features and predicts class probabilities.

registry.METHODS names the methods (the run-space axis, importable without torch); METHODS here maps
each name to its record, and an import-time assert keeps the two in step.

Two kinds of fitted model:
    Linear      W [d, K], b [K]; K = 1 for a binary task (one logit or decision value for classes[1]).
                logreg and ridge. Probabilities are logreg.predict_proba: sigmoid for K = 1, softmax
                otherwise. For ridge they are a monotone map of the decision values, for ranking (AUROC)
                only, not calibrated.
    Neighbours  the standardized training set itself. kNN.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as nnf

from pathomap import logreg, registry

Proba = torch.Tensor  # [n, K_classes] float32, rows sum to 1
Diagnostics = dict[str, float]  # written to folds.csv as inner_<name> and refit_<name>


@dataclass(frozen=True)
class Linear:
    W: torch.Tensor  # [d, K] float32
    b: torch.Tensor  # [K] float32

    def proba(self, x: torch.Tensor) -> Proba:
        return logreg.predict_proba(self.W, self.b, x)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"W": self.W.cpu().numpy(), "b": self.b.cpu().numpy()}


@dataclass(frozen=True)
class Neighbours:
    """Cosine kNN with votes weighted by 1 / (training count of the neighbour's class), so a majority
    class does not swamp balanced accuracy. Neighbours are ordered by similarity, ties to the lower
    training row; k above the training set size uses every training slide."""

    unit: torch.Tensor  # [n, d] training features, rows scaled to unit norm
    y: torch.Tensor  # [n] class index
    weight: torch.Tensor  # [K] 1 / training count of each class
    k: int

    @classmethod
    def build(cls, x: torch.Tensor, y: torch.Tensor, n_classes: int, k: int) -> Neighbours:
        counts = torch.bincount(y, minlength=n_classes).to(x.dtype)
        return cls(nnf.normalize(x, dim=1), y, 1 / counts, k)

    def proba(self, x: torch.Tensor) -> Proba:
        return self.vote(self.nearest(x, self.k), self.k)

    def nearest(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """[m, min(k, n)] training rows nearest each row of x, most similar first."""
        k = min(k, len(self.unit))
        query = nnf.normalize(x, dim=1)
        chunk = max(1, KNN_CHUNK_ELEMENTS // len(self.unit))
        parts = [
            (query[i:i + chunk] @ self.unit.T).sort(dim=1, descending=True, stable=True).indices[:, :k]
            for i in range(0, len(query), chunk)
        ]
        return torch.cat(parts) if parts else torch.zeros(0, k, dtype=torch.long, device=x.device)

    def vote(self, nearest: torch.Tensor, k: int) -> Proba:
        neighbour_class = self.y[nearest[:, :k]]
        votes = torch.zeros(len(nearest), len(self.weight), dtype=self.weight.dtype, device=self.weight.device)
        votes.scatter_add_(1, neighbour_class, self.weight[neighbour_class])
        return votes / votes.sum(1, keepdim=True)

    def arrays(self) -> dict[str, np.ndarray]:
        return {}


Model = Linear | Neighbours


@dataclass(frozen=True)
class Method:
    """What probe.cross_validate needs from a method. It never looks at the method's name."""

    param: str
    """The hyperparameter: folds.csv columns best_<param> and inner_bacc_<param>=<value>, model.npz key."""
    grid: tuple
    """Values the inner search tries. A tie in mean inner balanced accuracy goes to the first."""
    fit_predict: Callable[[Sequence[torch.Tensor], Sequence[torch.Tensor], Sequence[torch.Tensor], int],
                          tuple[list[list[Proba]], Diagnostics]]
    """(train xs, train ys, validation xs, n_classes) -> (proba[set][grid index] on that set's
    validation x, diagnostics): every grid value on every inner training set, batched as the method likes."""
    fit: Callable[[torch.Tensor, torch.Tensor, object, int], tuple[Model, Diagnostics]]
    """(x, y, value, n_classes) -> the model refitted at the chosen value."""
    restore: Callable[[dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor, object, int], Model]
    """(model.arrays() back on a device, standardized training x or None, training y, value, n_classes)."""
    needs_training_features: bool
    """restore needs the standardized training features (read back from the pool store)."""
    config: Mapping[str, object] = field(default_factory=dict)
    """Written to metrics.json config."""


KNN_CHUNK_ELEMENTS = 1 << 25
"""Query rows per similarity block x training rows: bounds the sort's memory to about 400 MB."""
ALPHA_GRID = (1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5)
K_GRID = (5, 10, 20, 50, 100)


def _logreg_fit_predict(xs, ys, val_xs, n_classes):
    W, b, max_grad = logreg.fit(list(xs), list(ys), logreg.C_GRID, n_classes)
    _warn_unconverged("inner", max_grad)
    proba = [[logreg.predict_proba(W[f, g], b[f, g], xv) for g in range(len(logreg.C_GRID))]
             for f, xv in enumerate(val_xs)]
    return proba, {"max_grad": max_grad}


def _logreg_fit(x, y, C, n_classes):
    W, b, max_grad = logreg.fit([x], [y], [C], n_classes)
    _warn_unconverged("refit", max_grad)
    return Linear(W[0, 0], b[0, 0]), {"max_grad": max_grad}


def _warn_unconverged(fit: str, max_grad: float) -> None:
    if max_grad > logreg.TOL:
        print(f"warning: {fit} fit did not converge (max |grad| {max_grad:.2e})", flush=True)


def ridge_solve(x: torch.Tensor, y: torch.Tensor, alphas: Sequence[float], n_classes: int) -> list[Linear]:
    """sklearn RidgeClassifier at each alpha: targets +-1 (one column for binary, one per class
    otherwise), minimize ||T - X W - b||^2 + alpha ||W||^2 with b unpenalized (by centering). Every
    alpha from one eigendecomposition of the smaller Gram matrix, in float64 on x's device; W and b
    are returned in x's dtype."""
    x64 = x.double()
    one_hot = nnf.one_hot(y, n_classes).double()
    targets = 2 * (one_hot[:, 1:] if n_classes == 2 else one_hot) - 1
    x_mean, t_mean = x64.mean(0), targets.mean(0)
    xc, tc = x64 - x_mean, targets - t_mean
    alpha = torch.tensor(alphas, dtype=torch.float64, device=x.device)[:, None, None]
    if len(xc) >= xc.shape[1]:
        s, V = torch.linalg.eigh(xc.T @ xc)
        W = V @ ((V.T @ (xc.T @ tc)) / (s.clamp(min=0)[:, None] + alpha))
    else:
        s, U = torch.linalg.eigh(xc @ xc.T)
        W = xc.T @ (U @ ((U.T @ tc) / (s.clamp(min=0)[:, None] + alpha)))
    b = t_mean - x_mean @ W
    return [Linear(W[g].to(x.dtype), b[g].to(x.dtype)) for g in range(len(alphas))]


def _ridge_fit_predict(xs, ys, val_xs, n_classes):
    return [[m.proba(xv) for m in ridge_solve(x, y, ALPHA_GRID, n_classes)]
            for x, y, xv in zip(xs, ys, val_xs)], {}


def _knn_fit_predict(xs, ys, val_xs, n_classes):
    proba = []
    for x, y, xv in zip(xs, ys, val_xs):
        model = Neighbours.build(x, y, n_classes, max(K_GRID))
        nearest = model.nearest(xv, max(K_GRID))
        proba.append([model.vote(nearest, k) for k in K_GRID])
    return proba, {}


def _restore_linear(arrays, x, y, value, n_classes):
    return Linear(arrays["W"], arrays["b"])


METHODS: Mapping[str, Method] = {
    "logreg": Method(
        param="C",
        grid=tuple(logreg.C_GRID),
        fit_predict=_logreg_fit_predict,
        fit=_logreg_fit,
        restore=_restore_linear,
        needs_training_features=False,
        config={
            "model": "per-fold standardization + L2 logistic regression (torch batched Newton-CG, sklearn objective)",
            "C_grid": logreg.C_GRID,
            "tol": logreg.TOL,
            "max_newton": logreg.MAX_NEWTON,
            "max_cg": logreg.MAX_CG,
            "max_line_search": logreg.MAX_LINE_SEARCH,
        },
    ),
    "ridge": Method(
        param="alpha",
        grid=ALPHA_GRID,
        fit_predict=_ridge_fit_predict,
        fit=lambda x, y, alpha, n_classes: (ridge_solve(x, y, [alpha], n_classes)[0], {}),
        restore=_restore_linear,
        needs_training_features=False,
        config={
            "model": "per-fold standardization + ridge classifier (sklearn RidgeClassifier objective: +-1 targets, "
                     "sum of squared errors + alpha ||W||^2, unpenalized intercept; exact solve in float64)",
            "alpha_grid": list(ALPHA_GRID),
            "probabilities": "sigmoid (binary) or softmax of the decision values: for ranking (AUROC) only, "
                             "not calibrated",
        },
    ),
    "knn": Method(
        param="k",
        grid=K_GRID,
        fit_predict=_knn_fit_predict,
        fit=lambda x, y, k, n_classes: (Neighbours.build(x, y, n_classes, k), {}),
        restore=lambda arrays, x, y, k, n_classes: Neighbours.build(x, y, n_classes, int(k)),
        needs_training_features=True,
        config={
            "model": "per-fold standardization + k nearest neighbours by cosine similarity, votes weighted by "
                     "1 / training count of the neighbour's class; ties in similarity go to the lower training "
                     "row; k is capped at the training set size",
            "k_grid": list(K_GRID),
            "probabilities": "normalized weighted votes",
        },
    ),
}
assert tuple(METHODS) == registry.METHODS, "registry.METHODS and methods.METHODS list the same methods in order"
