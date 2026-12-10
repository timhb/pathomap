"""probe.cross_validate with method logreg is linear_probe_lung.probe() unchanged: same folds table
(plus the accuracy column), same probabilities, bit for bit.

tests/fixtures/linear_probe_lung.py is scripts/linear_probe_lung.py from before the package, kept
verbatim as the reference (only its default demographics path is now relative). OLD_LINEAR_PROBE points the test at another copy.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from pathomap import methods, probe, registry

OLD = os.environ.get("OLD_LINEAR_PROBE") or Path(__file__).parent / "fixtures/linear_probe_lung.py"
LUNG = registry.REPO / "embeddings/conch_v15_meanpool_by_organ"  # read-only output of the old scripts


@pytest.fixture(scope="module")
def old():
    spec = importlib.util.spec_from_file_location("linear_probe_lung", Path(OLD))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic():
    """3 classes, 120 patients with 1-4 slides each, 16 features with class signal."""
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(120), rng.integers(1, 5, size=120))
    label = rng.integers(0, 3, size=120)[patients]
    X = rng.normal(size=(len(patients), 16)) + 0.8 * np.eye(3, 16)[label] * 3
    return X.astype(np.float32), np.array(["a", "b", "c"])[label], np.array([f"p{p}" for p in patients])


def _real_lung_sex():
    """The first 400 H&E left-lung slides with a known sex, from the old conch_v15 by-organ store."""
    meta = pd.read_csv(LUNG / "left_lung.csv", dtype=str).assign(row=lambda d: np.arange(len(d)))
    with h5py.File(LUNG / "left_lung.h5", "r") as f:
        X = f["embeddings"][:]
    sex = pd.read_csv(registry.DEMOGRAPHICS, dtype=str, usecols=["champs_deid", "sex"])
    meta = meta[(meta.stain == "he") & meta.champs_deid.notna()].merge(sex, on="champs_deid", validate="many_to_one")
    meta = meta[meta.sex.isin(["Male", "Female"])].head(400)
    return X[meta.row.to_numpy()], meta.sex.to_numpy(), meta.champs_deid.to_numpy()


@pytest.mark.parametrize("data", [_synthetic, _real_lung_sex], ids=["synthetic-3-class", "real-lung-sex"])
def test_cross_validate_equals_old_probe(old, data):
    X, y, groups = data()
    classes, proba, folds = old.probe(X, y, groups, 0, "cpu")
    new = probe.cross_validate(X, y, groups, methods.METHODS["logreg"], "cpu")
    assert isinstance(new, probe.CVResult)
    np.testing.assert_array_equal(new.classes, classes)
    np.testing.assert_array_equal(new.proba, proba)
    assert list(new.folds.columns) == [*folds.columns[:7], "accuracy", *folds.columns[7:]]
    pd.testing.assert_frame_equal(new.folds[folds.columns], folds, check_exact=True)
    print(f"{data.__name__}: {len(y)} rows, identical folds and probabilities; "
          f"balanced accuracy {folds.balanced_accuracy.mean():.4f}")
