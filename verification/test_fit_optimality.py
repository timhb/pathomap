"""Property: every model that `fit` in src/pathomap/logreg.py returns is the minimizer of
scikit-learn's L2 logistic-regression objective on its own training set, whatever else shares
the batch.

Checked per model, on that model's unpadded rows, independently of the torch code:
  1. Optimality certificate: the float64 numpy gradient of
         mean log-loss + ||W||^2 / (2 C n)   (intercept unpenalized)
     at the returned (W, b) has max |entry| <= GRAD_BOUND. The objective is convex, so a
     near-zero gradient means a near-optimal model.
  2. Oracle: refit with the stopping tolerance tightened to ORACLE_TOL, predict_proba agrees
     with sklearn LogisticRegression(C=C) fit to tol=1e-10. At the real TOL the two can differ
     by ~1e-3 when C is large (weak regularization makes the optimum flat), so the oracle uses
     the same code with a tighter stop; that guards the objective itself, not the tolerance.
  3. The `max_grad` that `fit` reports is not below the true gradient (it does not hide a
     non-converged model).

Batches mix training sets of different sizes, so the padding and masking path always runs.
Set PATHOMAP_FIT_SOURCE to check a different copy of the script (used by fit_mutants.py), and
PATHOMAP_FIT_DEVICE=cuda to run fit on the GPU the real probe uses (default cpu).
"""
import importlib.util
import os
import warnings
from pathlib import Path

import numpy as np
import torch
from hypothesis import HealthCheck, Phase, given, settings, strategies as st
from sklearn.linear_model import LogisticRegression

SOURCE = Path(os.environ.get("PATHOMAP_FIT_SOURCE", Path(__file__).parents[1] / "src/pathomap/logreg.py"))
spec = importlib.util.spec_from_file_location("logreg", SOURCE)
logreg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logreg)

# fit stops at float64 max|grad| <= TOL, then casts W, b to float32; allow for that cast.
GRAD_BOUND = 2 * logreg.TOL
DEVICE = os.environ.get("PATHOMAP_FIT_DEVICE", "cpu")
ORACLE_TOL = 1e-6
PROBA_ATOL = 1e-4

settings.register_profile(
    "default", max_examples=60, deadline=None, derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.register_profile(
    "deep", max_examples=1000, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
# Used by fit_mutants.py: a failure is all it needs, so skip shrinking.
settings.register_profile(
    "mutants", max_examples=60, deadline=None, derandomize=True,
    phases=[Phase.explicit, Phase.reuse, Phase.generate],
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


def true_gradient(X, y, W, b, C):
    """Gradient of sklearn's objective / (C n), float64, on unpadded data. W [d, K], b [K]."""
    n = len(X)
    z = X @ W + b
    if W.shape[1] == 1:
        e = 1 / (1 + np.exp(-z)) - y[:, None]
    else:
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        e = p - np.eye(W.shape[1])[y]
    return X.T @ e / n + W / (C * n), e.sum(0) / n


def sklearn_proba(X, y, C, X_eval):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(C=C, tol=1e-10, max_iter=100_000).fit(X, y)
    return model.predict_proba(X_eval)


@st.composite
def batches(draw):
    """A batch of standardized training sets that share d and the class count, with different n."""
    n_classes = draw(st.sampled_from([2, 3, 4]))
    d = draw(st.integers(1, 6))
    n_sets = draw(st.integers(1, 3))
    sizes = draw(st.lists(st.integers(3 * n_classes, 40), min_size=n_sets, max_size=n_sets))
    Cs = draw(st.lists(st.sampled_from(logreg.C_GRID), min_size=1, max_size=3, unique=True))
    seed = draw(st.integers(0, 2**32 - 1))
    signal = draw(st.sampled_from([0.0, 0.5, 2.0]))
    rng = np.random.default_rng(seed)
    sets = []
    for n in sizes:
        y = np.concatenate([np.arange(n_classes), rng.integers(0, n_classes, n - n_classes)])
        rng.shuffle(y)
        centers = rng.normal(size=(n_classes, d)) * signal
        X = centers[y] + rng.normal(size=(n, d)) * rng.choice([0.1, 1.0, 10.0], size=d)
        X_std, = logreg.standardize(torch.as_tensor(X, dtype=torch.float32, device=DEVICE))
        sets.append((X_std, torch.as_tensor(y, device=DEVICE)))
    return n_classes, sets, Cs


@given(batches())
def test_each_batched_model_minimizes_its_own_objective(batch):
    n_classes, sets, Cs = batch
    W, b, reported_grad = logreg.fit([x for x, _ in sets], [y for _, y in sets], Cs, n_classes)
    assert reported_grad <= logreg.TOL, f"fit did not converge: reported max|grad| {reported_grad:.2e}"

    for f, (x, y) in enumerate(sets):
        X, y = x.double().cpu().numpy(), y.cpu().numpy()
        for g, C in enumerate(Cs):
            Wfg, bfg = W[f, g].double().cpu().numpy(), b[f, g].double().cpu().numpy()
            gW, gb = true_gradient(X, y, Wfg, bfg, C)
            true_grad = max(np.abs(gW).max(), np.abs(gb).max())
            where = f"training set {f} (n={len(X)}) of {len(sets)}, C={C:g}, {n_classes} classes"
            assert true_grad <= GRAD_BOUND, f"{where}: true max|grad| {true_grad:.2e} > {GRAD_BOUND:.0e}"
            assert true_grad <= max(reported_grad, logreg.TOL) + logreg.TOL, (
                f"{where}: fit reported {reported_grad:.2e} but true max|grad| is {true_grad:.2e}"
            )

    tol, logreg.TOL = logreg.TOL, ORACLE_TOL
    try:
        W, b, tight_grad = logreg.fit([x for x, _ in sets], [y for _, y in sets], Cs, n_classes)
    finally:
        logreg.TOL = tol
    assert tight_grad <= ORACLE_TOL, f"fit did not converge at TOL={ORACLE_TOL:g}: max|grad| {tight_grad:.2e}"
    for f, (x, y) in enumerate(sets):
        for g, C in enumerate(Cs):
            where = f"training set {f} (n={len(x)}) of {len(sets)}, C={C:g}, {n_classes} classes"
            ours = logreg.predict_proba(W[f, g], b[f, g], x).double().cpu().numpy()
            X = x.double().cpu().numpy()
            theirs = sklearn_proba(X, y.cpu().numpy(), C, X)
            np.testing.assert_allclose(ours, theirs, atol=PROBA_ATOL, err_msg=f"{where}: differs from sklearn")
