"""One probe run: select the run's slides, nested grouped CV with the spec's method, write one run dir.

This module writes run dirs and owns their layout under registry.PROBES:

    <spec.key>/metrics.json         status "done" or "skipped", spec, fingerprint, counts, attrition,
                                    metrics, confusion matrices (pooled and per fold), final model, config
    <spec.key>/folds.csv            per outer fold: n, best <param>, metrics, inner scores, diagnostics (done only)
    <spec.key>/predictions.csv      out-of-fold probabilities per slide, with its outer fold        (done only)
    <spec.key>/confusion_matrix.csv pooled out-of-fold; rows true, columns predicted               (done only)
    <spec.key>/model.npz            the 5 outer-fold models and the final model; see load_model    (done only)

runs.py is the read side (listing, metrics.json), kept free of torch so readers start fast.

A run dir is assembled under PROBES/.tmp/ and published with files.publish_dir, so it exists only when
complete. Its `fingerprint` names the inputs it was computed from (see `select`): a run is done when
its stored fingerprint equals the current one, stale when they differ. Rerunning a done spec is a
no-op; a stale dir is retired and replaced; a second worker racing on the same spec loses the rename
and discards its copy. Failures (OOM, a node dying) leave nothing behind, so the spec stays pending.

The CV procedure is the one linear_probe_lung.py used, for every method: outer StratifiedGroupKFold(5,
shuffle=True, random_state=SEED) by champs_deid; inner StratifiedGroupKFold(5, shuffle=True,
random_state=SEED) on each outer train part picks the method's hyperparameter (C for logreg) from its
grid on mean balanced accuracy; per-fold standardization; refit at the best value. The final model
repeats the search over all selected slides, whose inner folds are then the outer folds, and refits on
all of them. With method logreg the outer folds and probabilities are linear_probe_lung.py's, bit for bit.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from pathomap import files, methods, pool, registry
from pathomap.methods import Method
from pathomap.pool import Coverage, Pooled
from pathomap.registry import RunSpec
from pathomap.runs import METRICS

SEED = 0
"""Fixed, not a flag: the seed is not part of RunSpec, so a second seed would collide in one run dir."""
FOLDS = 5  # outer and inner; registry.MIN_CASES_PER_CLASS is derived from it (5 x 5)
FINAL = -1
"""The fold index of the final model, fitted on every selected slide."""


@dataclass(frozen=True)
class Selection:
    """The slides one run probes, aligned row by row."""

    meta: pd.DataFrame  # slide_id, champs_deid, organ_label, country, label; one row per probed slide
    rows: np.ndarray  # [n] row of each slide in the encoder's Pooled.X
    attrition: list[tuple[str, int]]  # slides left after each applied filter, in order
    class_cases: dict[str, int]  # kept class -> distinct cases
    dropped_classes: dict[str, int]  # class -> distinct cases, for classes under MIN_CASES_PER_CLASS
    fingerprint: str


@dataclass(frozen=True)
class Skipped:
    """A deterministic non-result: rerunning the spec on the same inputs would skip again."""

    reason: str
    attrition: list[tuple[str, int]] = field(default_factory=list)
    class_cases: dict[str, int] = field(default_factory=dict)
    dropped_classes: dict[str, int] = field(default_factory=dict)
    fingerprint: str = ""


@dataclass(frozen=True)
class Scaler:
    """Per-fold standardization: the same arithmetic as logreg.standardize, keeping mean and std."""

    mean: torch.Tensor  # [d]
    std: torch.Tensor  # [d], zeros replaced by 1

    @classmethod
    def of(cls, train: torch.Tensor) -> Scaler:
        mean, std = train.mean(0), train.std(0, unbiased=False)
        std[std == 0] = 1
        return cls(mean, std)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


@dataclass(frozen=True)
class FoldModel:
    """One fitted model as model.npz stores it."""

    fold: int  # outer fold, or FINAL
    value: object  # the chosen hyperparameter
    train: np.ndarray  # [n] bool: the selected slides it was fitted on
    mean: np.ndarray  # [d] float32
    std: np.ndarray  # [d] float32
    arrays: dict[str, np.ndarray]  # the method's model arrays (W and b for linear models)


@dataclass(frozen=True)
class CVResult:
    classes: np.ndarray  # [K] str, sorted
    proba: np.ndarray  # [n, K] out-of-fold probabilities
    fold: np.ndarray  # [n] outer fold of each slide
    folds: pd.DataFrame  # one row per outer fold (linear_probe_lung.py's columns, then accuracy)
    final: dict  # the final model's row: best value, inner scores, diagnostics
    models: list[FoldModel]  # outer folds 0..FOLDS-1, then FINAL


def run(spec: RunSpec, slides: pd.DataFrame, pooled: Pooled, device: str, force: bool = False) -> str:
    """Run one spec end to end and publish its dir. Returns "done", "skipped" or "exists".

    `slides` is slides.load(); `pooled` is pool.load_pooled(spec.encoder, spec.pooling). Both are
    passed in so a sweep array task loads them once for all its runs. "exists" means a run dir with
    the current fingerprint was already there, or another attempt published one first.
    """
    t0 = time.time()
    selection = select(slides, pooled.coverage, spec)
    if not force and stored_fingerprint(spec) == selection.fingerprint:
        return "exists"
    outcome: Selection | Skipped = selection
    cv = None
    if isinstance(selection, Selection):
        meta = selection.meta
        print(f"{spec.key}: {len(meta):,} slides, {meta.champs_deid.nunique():,} cases, "
              f"classes {selection.class_cases}, dropped {selection.dropped_classes}", flush=True)
        cv = cross_validate(pooled.X[selection.rows], meta.label.to_numpy(), meta.champs_deid.to_numpy(),
                            methods.METHODS[spec.method], device)
        if isinstance(cv, Skipped):
            outcome = Skipped(cv.reason, selection.attrition, selection.class_cases, selection.dropped_classes,
                              selection.fingerprint)
            cv = None
    if isinstance(outcome, Skipped):
        print(f"{spec.key}: skipped, {outcome.reason}", flush=True)

    tmp = files.tmp_path(registry.PROBES / ".tmp" / spec.key.replace("/", "__"))
    tmp.mkdir(parents=True)
    _write_run(tmp, spec, outcome, cv, time.time() - t0, device)
    final = run_dir(spec)
    if final.exists():
        if not force and stored_fingerprint(spec) == outcome.fingerprint:
            shutil.rmtree(tmp)
            return "exists"
        files.retire(final, registry.PROBES / ".trash")
    if not files.publish_dir(tmp, final):
        return "exists"
    return "done" if cv is not None else "skipped"


def select(slides: pd.DataFrame, coverage: Coverage, spec: RunSpec) -> Selection | Skipped:
    """Which slides a run probes, and their labels. Pure: no I/O, no randomness.

    Filters, in order; each applied one appends (name, slides left) to attrition:
        pooled      slide pooled for spec.encoder
        case        champs_deid not NA (CV groups by patient; countries come from demographics)
        organ       slides.organ in registry.ORGAN_CHOICES[spec.organ]; not applied when the task
                    is not organ_filtered (stain: every reference-labelled slide, whatever its organ)
        scope       slides.country == spec.scope, unless the scope is global
        stain       slides.stain_pred in registry.STAIN_FILTERS[spec.stain], unless that is None
        label       slides[task.label] not NA, and in task.classes when the task fixes them
        min_cases   classes with < MIN_CASES_PER_CLASS distinct champs_deid are dropped
    Returns Skipped when fewer than 2 classes remain.

    The fingerprint is a digest of (slide_id, champs_deid, label, feature file) over the rows that
    pass the label filter, so it changes exactly when a relabelled, regrouped, added, removed or
    re-extracted slide could change the result or the recorded class counts. Code changes are not
    part of it.
    """
    task = registry.TASKS[spec.task]
    label = slides[task.label]
    stains = registry.STAIN_FILTERS[spec.stain]
    filters = [
        ("pooled", slides.slide_id.isin(coverage.slide_ids)),
        ("case", slides.champs_deid.notna()),
        ("organ", slides.organ.isin(registry.ORGAN_CHOICES[spec.organ]) if task.organ_filtered else None),
        ("scope", slides.country == spec.scope if spec.scope != registry.GLOBAL else None),
        ("stain", slides.stain_pred.isin(stains) if stains is not None else None),
        ("label", label.notna() & label.isin(task.classes) if task.classes else label.notna()),
    ]
    keep = np.ones(len(slides), dtype=bool)
    attrition = []
    for name, mask in filters:
        if mask is not None:
            keep &= pd.Series(mask).fillna(False).to_numpy(dtype=bool)
            attrition.append((name, int(keep.sum())))

    rows = pd.DataFrame({
        "slide_id": slides.slide_id[keep].to_numpy(dtype=str),
        "champs_deid": slides.champs_deid[keep].to_numpy(dtype=str),
        "organ_label": slides.organ_label[keep].to_numpy(),
        "country": slides.country[keep].to_numpy(),
        "label": label[keep].to_numpy(dtype=str),
    })
    rows["pooled_row"] = coverage.rows(rows.slide_id.to_numpy())
    fingerprint = _fingerprint(rows, coverage.paths[rows.pooled_row.to_numpy()])

    cases = rows.groupby("label").champs_deid.nunique().sort_index()
    kept = {c: int(n) for c, n in cases.items() if n >= registry.MIN_CASES_PER_CLASS}
    dropped = {c: int(n) for c, n in cases.items() if n < registry.MIN_CASES_PER_CLASS}
    rows = rows[rows.label.isin(kept)].reset_index(drop=True)
    attrition.append(("min_cases", len(rows)))
    if len(kept) < 2:
        return Skipped(
            f"{len(kept)} class(es) with >= {registry.MIN_CASES_PER_CLASS} cases", attrition, kept, dropped, fingerprint
        )
    return Selection(rows.drop(columns="pooled_row"), rows.pooled_row.to_numpy(), attrition, kept, dropped, fingerprint)


def cross_validate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, method: Method, device: str) -> CVResult | Skipped:
    """Nested grouped CV, as linear_probe_lung.probe() did with any method, plus a split guard and
    the final model.

    Every outer test, outer train and inner train part must contain every class, or the run is
    skipped: logreg's fit has no finite optimum for a missing class's intercept (see the
    verify-logreg-fit skill's Coverage), kNN's vote weight is 1 / class count, and AUROC needs every
    class in the test part. The final model's inner folds are the outer folds, so they are covered.
    """
    classes, y_idx = np.unique(y, return_inverse=True)
    splits = _plan_splits(y, groups)
    for fold, (train, test, inner) in enumerate(splits):
        parts = [("train", train), ("test", test)] + [(f"inner {j} train", a) for j, (a, _) in enumerate(inner)]
        for part, idx in parts:
            missing = sorted(set(range(len(classes))) - set(y_idx[idx]))
            if missing:
                return Skipped(f"fold {fold} {part} lacks class {classes[missing[0]]}")

    X_all = torch.as_tensor(X, device=device, dtype=torch.float32)
    y_all = torch.as_tensor(y_idx, device=device)
    proba = np.zeros((len(y), len(classes)))
    test_fold = np.full(len(y), FINAL)
    folds, models = [], []
    for fold, (train, test, inner) in enumerate(splits):
        fitted = _search_and_refit(method, X_all, y_all, y_idx, train, inner, len(classes))
        proba[test] = fitted.model.proba(fitted.scaler.apply(X_all[test])).cpu().numpy()
        test_fold[test] = fold
        metrics = evaluate(y[test], proba[test], classes)
        folds.append({"fold": fold, "n_train": len(train), "n_test": len(test), **fitted.best, **metrics,
                      **fitted.scores, **fitted.diagnostics})
        models.append(fitted.saved(fold, train, len(y)))
        print({"fold": fold, **fitted.best, **metrics}, flush=True)

    everything = np.arange(len(y))
    fitted = _search_and_refit(method, X_all, y_all, y_idx, everything,
                               [(train, test) for train, test, _ in splits], len(classes))
    final = {"fold": FINAL, "n_train": len(y), **fitted.best, **fitted.scores, **fitted.diagnostics}
    models.append(fitted.saved(FINAL, everything, len(y)))
    print({"fold": "final", **fitted.best}, flush=True)
    return CVResult(classes, proba, test_fold, pd.DataFrame(folds), final, models)


@dataclass(frozen=True)
class _Fitted:
    """One search and refit: the chosen value, its folds.csv columns, and the refitted model."""

    value: object
    best: dict[str, object]  # best_<param>
    scores: dict[str, float]  # inner_bacc_<param>=<value>, per grid value
    diagnostics: dict[str, float]  # inner_<name>, refit_<name>
    scaler: Scaler
    model: methods.Model

    def saved(self, fold: int, train: np.ndarray, n: int) -> FoldModel:
        mask = np.zeros(n, dtype=bool)
        mask[train] = True
        return FoldModel(fold, self.value, mask, self.scaler.mean.cpu().numpy(), self.scaler.std.cpu().numpy(),
                         self.model.arrays())


def _search_and_refit(method: Method, X_all: torch.Tensor, y_all: torch.Tensor, y_idx: np.ndarray,
                      train: np.ndarray, inner: list[tuple[np.ndarray, np.ndarray]], n_classes: int) -> _Fitted:
    """Pick the method's value on mean inner balanced accuracy, then refit on `train` at that value."""
    scalers = [Scaler.of(X_all[a]) for a, _ in inner]
    proba, inner_diagnostics = method.fit_predict(
        [s.apply(X_all[a]) for s, (a, _) in zip(scalers, inner)], [y_all[a] for a, _ in inner],
        [s.apply(X_all[v]) for s, (_, v) in zip(scalers, inner)], n_classes)
    scores = np.array([
        [balanced_accuracy_score(y_idx[v], p.argmax(1).cpu()) for p in per_value]
        for per_value, (_, v) in zip(proba, inner)
    ]).mean(0)
    value = method.grid[scores.argmax()]
    scaler = Scaler.of(X_all[train])
    model, refit_diagnostics = method.fit(scaler.apply(X_all[train]), y_all[train], value, n_classes)
    return _Fitted(
        value,
        {f"best_{method.param}": value},
        {f"inner_bacc_{method.param}={v:g}": score for v, score in zip(method.grid, scores)},
        {**{f"inner_{k}": v for k, v in inner_diagnostics.items()}, **{f"refit_{k}": v for k, v in refit_diagnostics.items()}},
        scaler,
        model,
    )


def evaluate(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    pred = classes[proba.argmax(1)]
    auroc = (
        roc_auc_score(y == classes[1], proba[:, 1])
        if len(classes) == 2
        else roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)
    )
    return {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "auroc": auroc,
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": accuracy_score(y, pred),
    }


def run_dir(spec: RunSpec) -> Path:
    return registry.PROBES / spec.key


def stored_fingerprint(spec: RunSpec) -> str | None:
    """The fingerprint of the published run dir, or None if there is none."""
    path = run_dir(spec) / "metrics.json"
    try:
        return json.loads(path.read_text())["fingerprint"]
    except FileNotFoundError:
        return None


def state(spec: RunSpec, fingerprint: str) -> str:
    """"done" (run dir with this fingerprint), "stale" (run dir with another one) or "pending" (none)."""
    stored = stored_fingerprint(spec)
    return "pending" if stored is None else ("done" if stored == fingerprint else "stale")


def _plan_splits(y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]]:
    """[(outer_train, outer_test, [(inner_train, inner_val) x FOLDS]) x FOLDS]: the splits
    linear_probe_lung.probe() produced (StratifiedGroupKFold reads only y and groups), computed once
    so the guard and the fits agree."""
    placeholder = np.zeros((len(y), 1))
    splits = []
    for train, test in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(placeholder, y, groups):
        inner = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
        pairs = [(train[a], train[v]) for a, v in inner.split(placeholder[train], y[train], groups[train])]
        splits.append((train, test, pairs))
    return splits


def _fingerprint(rows: pd.DataFrame, paths: np.ndarray) -> str:
    lines = sorted(map("\t".join, zip(rows.slide_id, rows.champs_deid, rows.label, paths)))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def _write_run(tmp: Path, spec: RunSpec, outcome: Selection | Skipped, cv: CVResult | None,
               elapsed_s: float, device: str) -> None:
    """metrics.json always; folds.csv, predictions.csv, confusion_matrix.csv, model.npz for done runs."""
    task = registry.TASKS[spec.task]
    method = methods.METHODS[spec.method]
    result = {
        "status": "done" if cv is not None else "skipped",
        "reason": outcome.reason if isinstance(outcome, Skipped) else None,
        "spec": dataclasses.asdict(spec),
        "key": spec.key,
        "fingerprint": outcome.fingerprint,
        "method": spec.method,
        "label_column": task.label,
        "organ_filter": (
            sorted(registry.ORGAN_CHOICES[spec.organ]) if task.organ_filtered
            else f"none: task {spec.task} ignores the organ choice and keeps every slide with a "
                 f"{task.label} label, whatever its organ label"
        ),
        "classes": sorted(outcome.class_cases),
        "class_cases": outcome.class_cases,
        "dropped_classes": outcome.dropped_classes,
        "attrition": outcome.attrition,
        "n_slides": 0,
        "n_cases": 0,
    }
    if cv is not None:
        meta, folds = outcome.meta, cv.folds
        predicted = cv.classes[cv.proba.argmax(1)]
        diagnostics = [c.removeprefix("refit_") for c in folds if c.startswith("refit_")]  # logreg: max_grad
        result.update({
            "classes": cv.classes.tolist(),
            "class_counts": meta.label.value_counts().to_dict(),
            "n_slides": len(meta),
            "n_cases": int(meta.champs_deid.nunique()),
            "slides_by_organ_label": meta.organ_label.fillna("none").value_counts().to_dict(),
            **{f"{m}_mean": folds[m].mean() for m in METRICS},
            **{f"{m}_std": folds[m].std() for m in METRICS},
            **{name: float(folds[[f"inner_{name}", f"refit_{name}"]].to_numpy().max()) for name in diagnostics},
            "confusion_matrix": _confusion(meta.label, predicted, cv.classes),
            "folds": [
                {**row, "confusion_matrix": _confusion(meta.label[cv.fold == row["fold"]],
                                                       predicted[cv.fold == row["fold"]], cv.classes)}
                for row in folds.to_dict("records")
            ],
            "final_model": cv.final,
        })
        folds.to_csv(tmp / "folds.csv", index=False)
        meta.rename(columns={"label": task.label}).assign(
            fold=cv.fold, predicted=predicted, **{f"p_{c}": cv.proba[:, i] for i, c in enumerate(cv.classes)}
        ).to_csv(tmp / "predictions.csv", index=False)
        pd.DataFrame(
            confusion_matrix(meta.label, predicted, labels=cv.classes), index=cv.classes, columns=cv.classes
        ).rename_axis("true \\ predicted").to_csv(tmp / "confusion_matrix.csv")
        _write_models(tmp / "model.npz", spec, method, outcome, cv)
    result["elapsed_s"] = elapsed_s
    result["config"] = {
        "seed": SEED,
        "outer_cv": f"StratifiedGroupKFold({FOLDS}, shuffle=True, random_state={SEED}) by champs_deid",
        "inner_cv": f"StratifiedGroupKFold({FOLDS}, shuffle=True, random_state={SEED}) by champs_deid",
        "final_model": f"the same search over all selected slides (its inner folds are the outer folds), "
                       f"then a refit on all of them at the chosen {method.param}",
        "method": spec.method,
        **method.config,
        "min_cases_per_class": registry.MIN_CASES_PER_CLASS,
        "selection_metric": "balanced_accuracy",
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
        "torch": torch.__version__,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "sources": {
            "feature_index": str(registry.FEATURE_INDEX),
            "slide_table": str(registry.SLIDE_TABLE),
            "demographics": str(registry.DEMOGRAPHICS),
            "stain_classifier": str(registry.STAIN_CLASSIFIER),
        },
    }
    files.replace_json(tmp / "metrics.json", result)


def _confusion(y: pd.Series, predicted: np.ndarray, classes: np.ndarray) -> dict:
    """{"labels": classes, "counts": rows true, columns predicted}, as confusion_matrix.csv."""
    return {"labels": classes.tolist(), "counts": confusion_matrix(y, predicted, labels=classes).tolist()}


_RUN_ARRAYS = ("method", "param", "key", "fingerprint", "classes", "slide_ids", "y", "fold", "train", "mean", "std")
"""model.npz keys that every method writes; the chosen value is under the method's param, and every
other key is one of the method's model arrays."""


def _write_models(path: Path, spec: RunSpec, method: Method, selection: Selection, cv: CVResult) -> None:
    """model.npz, one row per model along the first axis (outer folds 0..4, then FINAL):

        fold [M] int, <param> [M] (the chosen value), train [M, n] bool, mean [M, d], std [M, d] float32,
        plus the method's arrays stacked (W [M, d, K] and b [M, K] for logreg and ridge; none for kNN),
        and per run: method, param, key, fingerprint, classes [K], slide_ids [n] (the selected slides,
        in predictions.csv order), y [n] (class index of each).
    """
    models = cv.models
    np.savez_compressed(
        path,
        method=np.array(spec.method), param=np.array(method.param), key=np.array(spec.key),
        fingerprint=np.array(selection.fingerprint), classes=cv.classes.astype(str),
        slide_ids=selection.meta.slide_id.to_numpy(dtype=str),
        y=np.searchsorted(cv.classes, selection.meta.label.to_numpy(dtype=str)),
        fold=np.array([m.fold for m in models]), **{method.param: np.array([m.value for m in models])},
        train=np.stack([m.train for m in models]), mean=np.stack([m.mean for m in models]),
        std=np.stack([m.std for m in models]),
        **{name: np.stack([m.arrays[name] for m in models]) for name in models[0].arrays},
    )


@dataclass(frozen=True)
class SavedModel:
    """One model of a run, ready to apply to pooled embeddings. Made by load_model."""

    method: str
    classes: np.ndarray  # [K] str; predict_proba's columns
    fold: int  # outer fold, or FINAL
    value: object  # the chosen hyperparameter
    scaler: Scaler
    model: methods.Model
    device: str

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """[n, K] probabilities for pooled embeddings X [n, d] (rows of pool.load_pooled(...).X)."""
        x = torch.as_tensor(X, device=self.device, dtype=torch.float32)
        return self.model.proba(self.scaler.apply(x)).cpu().numpy()


def load_model(run_dir: Path, fold: int = FINAL, device: str = "cpu", pooled: Pooled | None = None) -> SavedModel:
    """A done run's final model (fold=FINAL) or one outer-fold model, from its model.npz.

    kNN keeps no weights: its training embeddings are read back from the pool store, so pass `pooled`
    (pool.load_pooled(spec.encoder, spec.pooling)) to avoid loading it here. On the device the run
    used, an outer-fold model reproduces that fold's rows of predictions.csv exactly.
    """
    with np.load(run_dir / "model.npz") as npz:
        saved = {name: npz[name] for name in npz.files}
    method = methods.METHODS[str(saved["method"])]
    i = int(np.flatnonzero(saved["fold"] == fold)[0])
    value = saved[method.param][i].item()
    scaler = Scaler(torch.as_tensor(saved["mean"][i], device=device), torch.as_tensor(saved["std"][i], device=device))
    train = saved["train"][i]
    y_train = torch.as_tensor(saved["y"][train], device=device)
    x_train = None
    if method.needs_training_features:
        spec = RunSpec.from_key(str(saved["key"]))
        pooled = pooled or pool.load_pooled(spec.encoder, spec.pooling)
        rows = pooled.coverage.rows(saved["slide_ids"][train])
        x_train = scaler.apply(torch.as_tensor(pooled.X[rows], device=device, dtype=torch.float32))
    arrays = {name: torch.as_tensor(saved[name][i], device=device)
              for name in saved.keys() - {*_RUN_ARRAYS, method.param}}
    model = method.restore(arrays, x_train, y_train, value, len(saved["classes"]))
    return SavedModel(str(saved["method"]), saved["classes"], fold, value, scaler, model, device)
