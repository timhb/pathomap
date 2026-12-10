"""The `pathomap` command end to end on CPU over the tiny real store: probe, sweep plan, one sweep array
task, collect. Commands run through cli.main, the console script's entry point, in-process so the
redirected registry paths apply."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from pathomap import cli, probe, registry
from pathomap.registry import RunSpec


def test_probe_sweep_collect(world, capsys):
    cli.main(["probe", "--encoder", "conch_v15", "--pooling", "max", "--organ", "all", "--task", "sex", "--device", "cpu"])
    out = capsys.readouterr().out
    run = registry.PROBES / "logreg/conch_v15/max/all/global/he/sex"
    assert f"done: {run}" in out
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["status"] == "done" and metrics["spec"]["stain"] == "he"
    assert metrics["n_slides"] == 140 and metrics["class_cases"] == {"Female": 70, "Male": 70}
    assert metrics["config"]["device"] == "cpu" and metrics["max_grad"] <= metrics["config"]["tol"]
    assert [name for name, _ in metrics["attrition"]] == ["pooled", "case", "organ", "stain", "label", "min_cases"]
    assert 0 <= metrics["balanced_accuracy_mean"] <= 1 and len(metrics["folds"]) == 5
    predictions = pd.read_csv(run / "predictions.csv")
    assert list(predictions.columns) == ["slide_id", "champs_deid", "organ_label", "country", "sex", "fold", "predicted",
                                         "p_Female", "p_Male"]
    assert len(predictions) == 140 and predictions[["p_Female", "p_Male"]].sum(axis=1).round(6).eq(1).all()
    assert sorted(predictions.fold.unique()) == [0, 1, 2, 3, 4]
    with capsys.disabled():
        print(json.dumps({k: metrics[k] for k in ("key", "n_slides", "balanced_accuracy_mean", "auroc_mean", "max_grad")}))

    cli.main(["probe", "--encoder", "conch_v15", "--pooling", "max", "--organ", "all", "--task", "sex", "--device", "cpu"])
    assert capsys.readouterr().out.startswith("exists: ")

    cli.main(["sweep", "plan", "--encoder", "conch_v15", "--organ", "all", "--scope", "global", "KE",
              "--task", "sex", "stain", "scanner"])
    out = capsys.readouterr().out
    _show(capsys, out)
    # Per method, sex and scanner: 2 poolings x 2 scopes x 2 stain filters = 8 each; stain: 2 x 2 = 4.
    assert "60 runs in scope: 1 done, 0 stale, 59 pending, 0 waiting" in out
    manifest = next(registry.SWEEPS.glob("*.csv"))
    planned = pd.read_csv(manifest, dtype=str)
    assert list(planned.columns) == ["array_task", *registry.AXES] and registry.AXES["method"] == ("logreg", "ridge", "knn")
    assert len(planned) == 59 and planned.array_task.nunique() == 4
    assert f"{registry.SBATCH_GPU} --array=0-3%24 slurm/probe.sbatch results/sweeps/{manifest.name}" in out

    task = planned[(planned.pooling == "max") & (planned.scope == "global")]
    unit_runs = ["scanner/all", "scanner/he", "sex/all", "sex/he", "stain/all"]
    assert list(task.method + "/" + task.task + "/" + task.stain) == [
        f"{m}/{r}" for m in ("logreg", "ridge", "knn") for r in unit_runs if f"{m}/{r}" != "logreg/sex/he"
    ], "one unit holds every method, logreg first; the done logreg run is not planned"
    with pytest.raises(SystemExit) as exit_code:
        cli.main(["sweep", "run", str(manifest), "--index", task.array_task.iloc[0], "--device", "cpu"])
    out = capsys.readouterr().out
    assert exit_code.value.code == 0 and "failed" not in out, out
    _show(capsys, out.splitlines()[-1])

    cli.main(["collect", "--manifest", str(manifest)])
    out = capsys.readouterr().out
    _show(capsys, out)
    assert f"{manifest}: 14 of 59 runs have a run dir" in out
    summary = pd.read_csv(registry.PROBES / "summary.csv", dtype={"reason": str})
    assert len(summary) == 15 and set(summary.status) <= {"done", "skipped"}
    assert summary[summary.status == "skipped"].reason.notna().all()
    stain = summary[summary.task == "stain"].set_index("method")
    assert sorted(stain.index) == ["knn", "logreg", "ridge"]
    assert (stain.organ == "all").all() and (stain.stain == "all").all() and (stain.status == "done").all()
    assert (stain.classes == "he|ihc").all()
    assert (stain.n_slides == 170).all(), "every reference-labelled slide, whatever its organ label"
    _show(capsys, summary[["method", "task", "stain", "status", "balanced_accuracy_mean", "auroc_mean",
                           "accuracy_mean"]].to_string())

    stain_run = probe.run_dir(RunSpec.from_key("logreg/conch_v15/max/all/global/all/stain"))
    note = json.loads((stain_run / "metrics.json").read_text())["organ_filter"]
    assert note.startswith("none: task stain ignores the organ choice")


def _show(capsys, text: str) -> None:
    with capsys.disabled():
        print(text)


def test_one_worker_runs_many_array_tasks(world, capsys, monkeypatch):
    """`sweep run --index A B C` (an interactive worker) runs every listed task in one process and loads a
    pooled matrix once per consecutive (encoder, pooling); a rerun skips what is done."""
    from pathomap import pool

    cli.main(["sweep", "plan", "--method", "ridge", "--encoder", "conch_v15", "--organ", "all",
              "--scope", "global", "KE", "--task", "sex", "stain"])
    manifest = next(registry.SWEEPS.glob("*.csv"))
    planned = pd.read_csv(manifest, dtype=str)
    tasks = sorted(planned.array_task.astype(int).unique())
    assert len(tasks) == 4 and set(planned.method) == {"ridge"}
    capsys.readouterr()

    loads = []
    real_load = pool.load_pooled
    monkeypatch.setattr(pool, "load_pooled", lambda e, p: loads.append((e, p)) or real_load(e, p))
    with pytest.raises(SystemExit) as exit_code:
        cli.main(["sweep", "run", str(manifest), "--index", *map(str, tasks), "--device", "cpu"])
    out = capsys.readouterr().out
    assert exit_code.value.code == 0 and "failed" not in out, out
    assert loads == [("conch_v15", "max"), ("conch_v15", "mean")], "one load per consecutive (encoder, pooling)"
    assert all(probe.run_dir(RunSpec(**{a: r[a] for a in registry.AXES})).exists() for _, r in planned.iterrows())
    assert f"{len(tasks)} array tasks:" in out.splitlines()[-1]

    with pytest.raises(SystemExit):
        cli.main(["sweep", "run", str(manifest), "--index", *map(str, tasks), "--device", "cpu"])
    assert "'done'" not in capsys.readouterr().out, "a rerun finds every run done"
    with pytest.raises(SystemExit, match="not in"):
        cli.main(["sweep", "run", str(manifest), "--index", "99", "--device", "cpu"])
