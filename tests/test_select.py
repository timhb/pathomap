"""select(): filters, attrition, minimum cases and the fingerprint; run-dir states and publish races."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from conftest import cases, synthetic_slides

from pathomap import files, pool, probe, registry, slides
from pathomap.registry import RunSpec

AGE = RunSpec("logreg", "conch_v15", "mean", "lung", "global", "he", "age_group")


def _age_rows():
    """60 lung H&E cases in three age groups (30, 25, 5), plus slides each filter should remove."""
    return (cases(30, "a", age_group="Infant", organ_label="left_lung", stain_pred="he", country="KE")
            + cases(25, "b", age_group="Child", organ_label="right_lung", stain_pred="he", country="ZA")
            + cases(5, "c", age_group="Neonate", organ_label="left_lung", stain_pred="he", country="ZA")
            + cases(4, "liver", age_group="Infant", organ_label="liver", stain_pred="he", country="KE")
            + cases(3, "ihc", age_group="Infant", organ_label="left_lung", stain_pred="ihc", country="KE")
            + cases(2, "nolabel", organ_label="left_lung", stain_pred="he", country="KE")
            + [{"slide_id": "nocase", "organ_label": "left_lung", "stain_pred": "he", "age_group": "Infant"}])


def test_min_cases_drops_small_classes_and_records_attrition():
    table, coverage = synthetic_slides(_age_rows())
    unpooled = coverage.slide_ids != "a000"
    coverage = pool.Coverage(coverage.encoder, coverage.slide_ids[unpooled], coverage.paths[unpooled])

    sel = probe.select(table, coverage, AGE)
    assert isinstance(sel, probe.Selection)
    assert sel.class_cases == {"Child": 25, "Infant": 29}
    assert sel.dropped_classes == {"Neonate": 5}
    assert sel.attrition == [("pooled", 69), ("case", 68), ("organ", 64), ("stain", 61), ("label", 59), ("min_cases", 54)]
    assert sel.meta.slide_id.tolist() == sorted(sel.meta.slide_id)
    assert coverage.slide_ids[sel.rows].tolist() == sel.meta.slide_id.tolist(), "rows index the pooled matrix"
    assert set(sel.meta.label) == {"Child", "Infant"}


def test_fewer_than_two_classes_is_skipped_with_attrition():
    table, coverage = synthetic_slides(_age_rows())
    skipped = probe.select(table, coverage, RunSpec("logreg", "conch_v15", "mean", "lung", "KE", "he", "age_group"))
    assert isinstance(skipped, probe.Skipped)
    assert skipped.reason == f"1 class(es) with >= {registry.MIN_CASES_PER_CLASS} cases"
    assert skipped.class_cases == {"Infant": 30} and skipped.dropped_classes == {}
    assert dict(skipped.attrition)["scope"] == 35 and skipped.attrition[-1] == ("min_cases", 30)
    assert skipped.fingerprint


def test_fingerprint_tracks_the_selected_rows_only():
    table, coverage = synthetic_slides(_age_rows())
    base = probe.select(table, coverage, AGE).fingerprint
    assert probe.select(table, coverage, AGE).fingerprint == base

    relabelled = table.copy()
    relabelled.loc[relabelled.slide_id == "b003", "age_group"] = "Infant"
    assert probe.select(relabelled, coverage, AGE).fingerprint != base

    small_class = table.copy()
    small_class.loc[small_class.slide_id == "c001", "age_group"] = "Infant"
    assert probe.select(small_class, coverage, AGE).fingerprint != base, "dropped classes count too"

    unrelated = table.copy()
    unrelated.loc[unrelated.slide_id == "liver000", "age_group"] = "Child"
    assert probe.select(unrelated, coverage, AGE).fingerprint == base

    reextracted = pool.Coverage(coverage.encoder, coverage.slide_ids,
                                np.where(coverage.slide_ids == "a007", "/features/new/a007.h5", coverage.paths))
    assert probe.select(table, reextracted, AGE).fingerprint != base


SEX = RunSpec("logreg", "conch_v15", "mean", "all", "global", "he", "sex")


def test_done_stale_pending_and_stale_replacement(world):
    table, pooled = slides.load(), pool.load_pooled("conch_v15", "mean")
    current = probe.select(table, pooled.coverage, SEX).fingerprint
    assert probe.state(SEX, current) == "pending"

    assert probe.run(SEX, table, pooled, "cpu") == "done"
    assert probe.state(SEX, current) == "done"
    assert probe.run(SEX, table, pooled, "cpu") == "exists"

    changed = table.copy()
    flip = changed.index[changed.slide_id == probe.select(table, pooled.coverage, SEX).meta.slide_id[0]]
    changed.loc[flip, "sex"] = "Male" if changed.loc[flip[0], "sex"] == "Female" else "Female"
    new = probe.select(changed, pooled.coverage, SEX).fingerprint
    assert new != current and probe.state(SEX, new) == "stale"

    assert probe.run(SEX, changed, pooled, "cpu") == "done"
    assert probe.stored_fingerprint(SEX) == new and probe.state(SEX, new) == "done"
    assert _leftovers() == []


def test_publish_dir_first_wins(tmp_path):
    final = tmp_path / "run"
    first, second = tmp_path / ".a", tmp_path / ".b"
    for d, text in ((first, "first"), (second, "second")):
        d.mkdir()
        (d / "metrics.json").write_text(text)
    assert files.publish_dir(first, final) is True
    assert files.publish_dir(second, final) is False
    assert (final / "metrics.json").read_text() == "first"
    assert not first.exists() and not second.exists()


def test_two_attempts_race_on_one_spec(world):
    """Two processes run the same spec at once: one publishes, the other finds it published."""
    attempt = (
        "from pathlib import Path\n"
        "from pathomap import pool, probe, registry, slides\n"
        f"registry.EMBEDDINGS = Path({str(registry.EMBEDDINGS)!r})\n"
        f"registry.SLIDE_TABLE = Path({str(registry.SLIDE_TABLE)!r})\n"
        f"registry.PROBES = Path({str(registry.PROBES)!r})\n"
        "spec = registry.RunSpec.from_key('logreg/conch_v15/max/all/global/all/stain')\n"
        "print('OUTCOME', probe.run(spec, slides.load(), pool.load_pooled('conch_v15', 'max'), 'cpu'))\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", attempt], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for _ in range(2)]
    logs = [p.communicate(timeout=600)[0] for p in procs]
    outcomes = sorted(line.split()[-1] for log in logs for line in log.splitlines() if line.startswith("OUTCOME"))
    assert outcomes == ["done", "exists"], logs

    run = probe.run_dir(RunSpec.from_key("logreg/conch_v15/max/all/global/all/stain"))
    assert sorted(p.name for p in run.iterdir()) == ["confusion_matrix.csv", "folds.csv", "metrics.json", "model.npz", "predictions.csv"]
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["status"] == "done" and len(pd.read_csv(run / "predictions.csv")) == metrics["n_slides"]
    assert _leftovers() == []


def _leftovers() -> list[str]:
    """Anything an attempt left in the scratch dirs (discarded copies, retired runs)."""
    return [str(p) for d in (".tmp", ".trash") for p in (registry.PROBES / d).glob("*")]
