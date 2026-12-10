"""Many runs: freeze the runnable, not-yet-done part of the run space into a manifest, execute one
array task of it, and collect every run dir into one table.

Owns registry.SWEEPS/<stamp>.csv (written once by `plan`, never modified, so the array index -> runs
mapping SLURM fixed at submission cannot shift under running tasks) and registry.PROBES/summary.csv
(written only by `collect`). Run dirs belong to probe.py; this module reads them through runs.py.

Resumability is a property of the run dirs, not of the manifest: a manifest lists runs that were
pending or stale when it was planned; tasks skip runs that are done by the time they get there;
after a partial or failed sweep, `sweep plan` again lists exactly what is still missing.
"""
from __future__ import annotations

import dataclasses
import time
import traceback
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

from pathomap import files, pool, probe, registry, runs, slides
from pathomap.registry import RunSpec

MANIFEST_COLUMNS = ("array_task", *registry.AXES)
SUBMIT_CONCURRENCY = 24


def plan(choices: dict[str, list[str]], concurrency: int = SUBMIT_CONCURRENCY) -> Path | None:
    """Write a manifest of the runs that are pending or stale and runnable now, and print the submit line.

    Runnable means the slide table exists and the encoder is fully pooled. Runs blocked on either
    are counted, not planned: plan again when they are ready. Returns None (and writes nothing) when
    nothing is runnable.
    """
    specs = registry.all_specs(**choices)
    blockers = []
    table = slides.load() if registry.SLIDE_TABLE.exists() else None
    if table is None:
        blockers.append(f"the slide table ({registry.SLIDE_TABLE}): {registry.SBATCH_CPU} slurm/slides.sbatch")
    encoders = [e for e in registry.ENCODERS if any(s.encoder == e for s in specs)]
    coverages = {e: pool.coverage(e) for e in encoders if pool.is_complete(e)}
    waiting = [e for e in encoders if e not in coverages]
    if waiting:
        blockers.append(f"pooling of {', '.join(waiting)}: uv run pathomap pool status")

    counts: Counter[str] = Counter()
    fingerprints: dict[RunSpec, str] = {}  # select() ignores the method, so a run's methods share one
    todo = []
    if table is not None and coverages:
        print(f"comparing {len(specs):,} runs with their run dirs", flush=True)
    for spec in specs:
        if table is None or spec.encoder not in coverages:
            counts["waiting"] += 1
            continue
        same_selection = dataclasses.replace(spec, method=registry.METHODS[0])
        if same_selection not in fingerprints:
            fingerprints[same_selection] = probe.select(table, coverages[spec.encoder], spec).fingerprint
        current = probe.state(spec, fingerprints[same_selection])
        counts[current] += 1
        if current != "done":
            todo.append(spec)
    print(f"{len(specs):,} runs in scope: {counts['done']:,} done, {counts['stale']:,} stale, "
          f"{counts['pending']:,} pending, {counts['waiting']:,} waiting")
    for blocker in blockers:
        print(f"  waiting on {blocker}")
    if not todo:
        print("nothing to run now: no manifest written")
        return None

    manifest = pd.DataFrame([vars(s) for s in todo], columns=list(registry.AXES))
    manifest.insert(0, "array_task", pd.factorize(pd.Series([s.unit for s in todo]))[0])
    path = _publish_manifest(manifest)
    registry.LOGS.mkdir(parents=True, exist_ok=True)
    n_tasks = int(manifest.array_task.max()) + 1
    print(f"wrote {path}: {len(manifest):,} runs in {n_tasks:,} array tasks")
    print(f"submit from the repo root:  {registry.SBATCH_GPU} --array=0-{n_tasks - 1}%{concurrency} slurm/probe.sbatch "
          f"{_relative(path)}")
    return path


def run_array_tasks(manifest: Path, array_tasks: list[int], device: str) -> int:
    """Execute the runs of the given array tasks, task by task, in one process. Returns the number of
    runs that raised.

    A SLURM array task passes one index. An interactive worker passes many: the slide table is loaded
    once and a pooled matrix is reused while consecutive tasks share its (encoder, pooling), so a
    worker pays the process start and each matrix load once instead of once per task.
    """
    rows = pd.read_csv(manifest, dtype=str)
    rows["array_task"] = rows.array_task.astype(int)
    unknown = sorted(set(array_tasks) - set(rows.array_task))
    if unknown:
        raise SystemExit(f"array task(s) {unknown[:5]} not in {manifest} (0-{rows.array_task.max()})")
    t_all = time.time()
    table = slides.load()
    pooled = None
    outcomes: Counter[str] = Counter()
    for n, array_task in enumerate(array_tasks, 1):
        task_rows = rows[rows.array_task == array_task]
        specs = [RunSpec(**{axis: row[axis] for axis in registry.AXES}) for _, row in task_rows.iterrows()]
        encoder, pooling = specs[0].encoder, specs[0].pooling
        t0 = time.time()
        if pooled is None or (pooled.coverage.encoder, pooled.pooling) != (encoder, pooling):
            pooled = None  # free the previous matrix before loading the next
            pooled = pool.load_pooled(encoder, pooling)
        print(f"array task {array_task} ({n}/{len(array_tasks)}): {len(specs)} runs on {encoder}/{pooling} "
              f"({len(pooled.X):,} slides, loaded in {time.time() - t0:.0f}s)", flush=True)
        task_outcomes: Counter[str] = Counter()
        for spec in specs:
            try:
                task_outcomes[probe.run(spec, table, pooled, device)] += 1
            except Exception:
                traceback.print_exc()
                print(f"{spec.key}: failed", flush=True)
                task_outcomes["failed"] += 1
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        outcomes.update(task_outcomes)
        print(f"array task {array_task}: {dict(task_outcomes)} in {time.time() - t0:.0f}s", flush=True)
    if len(array_tasks) > 1:
        print(f"{len(array_tasks)} array tasks: {dict(outcomes)} in {time.time() - t_all:.0f}s", flush=True)
    return outcomes["failed"]


def collect(manifest: Path | None = None) -> pd.DataFrame:
    """Read every run dir into PROBES/summary.csv (one row per run) and print counts by status and
    encoder. With a manifest, also list its runs that have no run dir yet (pending or failed), so a
    sweep's progress and its leftovers are one command."""
    summary = pd.DataFrame([runs.read_result(d) for d in runs.run_dirs()])
    if len(summary):
        summary = summary.sort_values(list(registry.AXES)).reset_index(drop=True)
    out = registry.PROBES / "summary.csv"
    files.replace_file(out, lambda tmp: summary.to_csv(tmp, index=False))
    counts = summary.status.value_counts().to_dict() if len(summary) else {}
    print(f"{len(summary):,} runs: {counts} -> {out}")
    if len(summary):
        print(pd.crosstab([summary.method, summary.encoder], summary.status).to_string())
    if manifest is not None:
        planned = pd.read_csv(manifest, dtype=str)
        missing = [
            spec for spec in (RunSpec(**{a: row[a] for a in registry.AXES}) for _, row in planned.iterrows())
            if not probe.run_dir(spec).exists()
        ]
        print(f"{manifest}: {len(planned) - len(missing):,} of {len(planned):,} runs have a run dir")
        for spec in missing:
            print(f"  missing {spec.key}")
    return summary


def _publish_manifest(manifest: pd.DataFrame) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    for attempt in range(100):
        path = registry.SWEEPS / (f"{stamp}.csv" if attempt == 0 else f"{stamp}-{attempt}.csv")
        tmp = files.tmp_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(tmp, index=False)
        if files.publish_file(tmp, path):
            return path
    raise RuntimeError(f"could not find a free manifest name for {stamp} in {registry.SWEEPS}")


def _relative(path: Path) -> Path:
    try:
        return path.relative_to(registry.REPO)
    except ValueError:
        return path
