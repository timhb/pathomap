"""Published run dirs as data: list them and read their metrics.json, without importing torch.

probe.py writes run dirs (its docstring has the layout); this module is the read side, so `collect`
and `report` stay fast to start. Reads only published dirs: temporary and retired ones live under
dot-directories of registry.PROBES and are never listed.
"""
from __future__ import annotations

import json
from pathlib import Path

from pathomap import registry

METRICS = ("balanced_accuracy", "auroc", "macro_f1", "accuracy")
"""Per outer fold in folds.csv and metrics.json "folds"; metrics.json also has <metric>_mean and _std."""


def run_dirs() -> list[Path]:
    """Every published run dir under registry.PROBES, sorted by run key."""
    pattern = "/".join(["*"] * len(registry.AXES)) + "/metrics.json"
    return sorted(
        p.parent for p in registry.PROBES.glob(pattern)
        if not any(part.startswith(".") for part in p.relative_to(registry.PROBES).parts)
    )


def read_metrics(run_dir: Path) -> dict:
    """A run dir's metrics.json, as probe._write_run wrote it."""
    return json.loads((run_dir / "metrics.json").read_text())


def read_result(run_dir: Path) -> dict:
    """One run's metrics.json flattened to a summary row (a row of summary.csv)."""
    m = read_metrics(run_dir)
    return {
        **m["spec"],
        "status": m["status"],
        "reason": m["reason"],
        "n_slides": m["n_slides"],
        "n_cases": m["n_cases"],
        "classes": "|".join(m["classes"]),
        "dropped_classes": "|".join(f"{c}:{n}" for c, n in m["dropped_classes"].items()),
        **{f"{metric}_{stat}": m.get(f"{metric}_{stat}") for metric in METRICS for stat in ("mean", "std")},
        "max_grad": m.get("max_grad"),
        "elapsed_s": m["elapsed_s"],
        "fingerprint": m["fingerprint"],
    }
