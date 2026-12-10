"""One run per method on the tiny real store: accuracy and confusion matrices in the outputs, and
model.npz read back by probe.load_model, which reproduces each outer fold's predictions.csv rows
exactly and whose final model matches a direct fit on every selected slide."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from test_methods import _link, knn_reference

from pathomap import logreg, methods, pool, probe, slides
from pathomap.registry import RunSpec


@pytest.mark.parametrize("method", list(methods.METHODS))
def test_run_writes_metrics_and_a_loadable_model(world, method):
    spec = RunSpec(method, "conch_v15", "max", "all", "global", "he", "sex")
    pooled = pool.load_pooled("conch_v15", "max")
    assert probe.run(spec, slides.load(), pooled, "cpu") == "done"
    run = probe.run_dir(spec)
    metrics = json.loads((run / "metrics.json").read_text())
    predictions = pd.read_csv(run / "predictions.csv", float_precision="round_trip")
    folds = pd.read_csv(run / "folds.csv")
    classes = ["Female", "Male"]
    assert metrics["method"] == method and metrics["key"].startswith(f"{method}/") and metrics["classes"] == classes
    param = methods.METHODS[method].param
    assert f"best_{param}" in folds and metrics["config"]["method"] == method

    for fold, rows in predictions.groupby("fold"):
        entry = metrics["folds"][fold]
        assert entry["accuracy"] == pytest.approx(accuracy_score(rows.sex, rows.predicted))
        assert entry["confusion_matrix"] == {"labels": classes,
                                             "counts": confusion_matrix(rows.sex, rows.predicted, labels=classes).tolist()}
    assert metrics["accuracy_mean"] == pytest.approx(folds.accuracy.mean())
    pooled_counts = confusion_matrix(predictions.sex, predictions.predicted, labels=classes).tolist()
    assert metrics["confusion_matrix"] == {"labels": classes, "counts": pooled_counts}
    assert pd.read_csv(run / "confusion_matrix.csv", index_col=0).to_numpy().tolist() == pooled_counts
    assert np.sum([f["confusion_matrix"]["counts"] for f in metrics["folds"]], axis=0).tolist() == pooled_counts

    with np.load(run / "model.npz") as npz:
        assert npz["fold"].tolist() == [0, 1, 2, 3, 4, probe.FINAL]
        assert (str(npz["key"]), str(npz["fingerprint"])) == (spec.key, metrics["fingerprint"])
        assert npz[param].tolist()[:5] == folds[f"best_{param}"].tolist()
        assert npz[param][-1] == metrics["final_model"][f"best_{param}"]
        assert npz["slide_ids"].tolist() == predictions.slide_id.tolist()
        assert npz["train"][-1].all() and (npz["train"][:5].sum(0) == 4).all()
        assert ("W" in npz) == (method != "knn")

    X = pooled.X[pooled.coverage.rows(predictions.slide_id.to_numpy(dtype=str))]
    p_columns = [f"p_{c}" for c in classes]
    for fold in range(5):
        model = probe.load_model(run, fold, pooled=pooled)
        test = (predictions.fold == fold).to_numpy()
        np.testing.assert_array_equal(model.predict_proba(X[test]), predictions.loc[test, p_columns].to_numpy(),
                                      err_msg=f"fold {fold}")

    final = probe.load_model(run)
    assert final.fold == probe.FINAL and final.classes.tolist() == classes
    y = np.searchsorted(classes, predictions.sex.to_numpy())
    np.testing.assert_allclose(final.scaler.mean.numpy(), X.astype(np.float64).mean(0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(final.scaler.std.numpy(), X.astype(np.float64).std(0), rtol=1e-4)
    np.testing.assert_allclose(final.predict_proba(X), _direct_final(method, X, y, final.value), atol=1e-4)


def _direct_final(method: str, X: np.ndarray, y: np.ndarray, value) -> np.ndarray:
    """The final model computed directly on every selected slide, outside probe.py."""
    if method == "logreg":
        x = logreg.standardize(torch.as_tensor(X))[0]
        W, b, _ = logreg.fit([x], [torch.as_tensor(y)], [value], 2)
        return logreg.predict_proba(W[0, 0], b[0, 0], x).numpy()
    x = (X - X.astype(np.float64).mean(0)) / X.astype(np.float64).std(0)
    if method == "ridge":
        return _link(RidgeClassifier(alpha=value, solver="cholesky").fit(x, y).decision_function(x))
    return knn_reference(x, y, x, int(value), 2)


def test_load_model_reads_knn_training_features_from_the_pool_store(world):
    spec = RunSpec("knn", "conch_v15", "mean", "all", "global", "he", "sex")
    pooled = pool.load_pooled("conch_v15", "mean")
    assert probe.run(spec, slides.load(), pooled, "cpu") == "done"
    predictions = pd.read_csv(probe.run_dir(spec) / "predictions.csv")
    X = pooled.X[pooled.coverage.rows(predictions.slide_id.to_numpy(dtype=str))]
    np.testing.assert_array_equal(probe.load_model(probe.run_dir(spec)).predict_proba(X),
                                  probe.load_model(probe.run_dir(spec), pooled=pooled).predict_proba(X))
