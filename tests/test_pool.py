"""Pooling on a small real subset of the feature index (60 conch_v15 slides) with tiny shards."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd
import pytest
from conftest import redirect

from pathomap import pool, registry

ENCODER = "conch_v15"
OLD_MEANPOOL = registry.REPO / "embeddings/conch_v15_meanpool/slides.h5"  # read-only
PROGRESS_LINE = re.compile(
    r"conch_v15 shard \d+ \[array \d+\]: \d+/\d+ slides \(\d+%\), \d+ failed, [\d.]+ slides/s, \d+ MB/s, ETA \S+"
)


@pytest.fixture
def small_index(tmp_path, real_index):
    """60 real conch_v15 slides, plus an older duplicate row for the first one whose file does not exist:
    the plan must keep the newest extraction, or that slide fails to pool."""
    usable = real_index[(real_index.encoder == ENCODER) & real_index.refused.isna()]
    picked = usable.drop_duplicates("slide_id").sample(60, random_state=1)
    older = picked.iloc[[0]].assign(timestamp="2000-01-01 00:00:00", path=str(tmp_path / "missing.h5"))
    path = tmp_path / "feature_index.csv"
    pd.concat([picked, older]).to_csv(path, index=False)
    return path, picked


def _shards_of(monkeypatch, picked, n):
    """A target shard size that splits the subset's bytes into n shards (with room for small changes)."""
    total = (picked.n_patches.astype(float) * registry.ENCODERS[ENCODER] * 4).sum()
    monkeypatch.setattr(pool, "TARGET_SHARD_BYTES", total / (n - 0.5))


def _total(table):
    return table.set_index("encoder").loc["total"]


def test_pool_plan_run_status_load(tmp_path, monkeypatch, small_index, capsys):
    index_path, picked = small_index
    redirect(monkeypatch, tmp_path, index_path)
    _shards_of(monkeypatch, picked, 4)

    planned = pool.plan()
    out = capsys.readouterr().out
    n = planned.array_index.nunique()
    assert n == 4
    assert f"submit from the repo root:  {registry.SBATCH_CPU} --array=0-3%40 slurm/pool.sbatch" in out
    assert sorted(planned.slide_id) == sorted(picked.slide_id)
    first = picked.iloc[0]
    assert planned.set_index("slide_id").path[first.slide_id] == first.path, "newest extraction kept"
    assert (tmp_path / "logs").is_dir(), "sbatch --output=logs/... needs logs/ before submission"

    with pytest.raises(pool.PoolingIncomplete) as missing:
        pool.load_pooled(ENCODER, "mean")
    assert missing.value.missing == sorted(planned.shard.unique().tolist())

    for i in range(n - 1):
        pool.run_shard(i, workers=2)
    log = capsys.readouterr().out
    finals = [line for line in PROGRESS_LINE.findall(log) if "(100%)" in line]
    assert len(finals) == n - 1 and all(", 0 failed," in line for line in finals), log
    print("sample progress lines:", *PROGRESS_LINE.findall(log)[:2], sep="\n  ")

    table = pool.status()
    assert (_total(table).done, _total(table).pending) == (n - 1, 1)
    assert table.attrs["resubmit"] == f"{registry.SBATCH_CPU} --array={n - 1}%40 slurm/pool.sbatch"
    assert not pool.is_complete(ENCODER)
    with pytest.raises(pool.PoolingIncomplete) as missing:
        pool.load_pooled(ENCODER, "max")
    assert len(missing.value.missing) == 1

    pool.run_shard(n - 1, workers=2)
    table = pool.status()
    print(table.to_string(index=False))
    assert (_total(table).done, _total(table).eta, table.attrs["resubmit"]) == (n, "0s", None)
    assert pool.is_complete(ENCODER)

    for pooling, reduce in [("mean", lambda f: f.astype(np.float64).mean(0)), ("max", lambda f: f.max(0))]:
        pooled = pool.load_pooled(ENCODER, pooling)
        assert pooled.coverage.slide_ids.tolist() == sorted(picked.slide_id)
        assert pooled.X.dtype == np.float32 and pooled.X.shape == (60, registry.ENCODERS[ENCODER])
        for row, (slide_id, path) in enumerate(zip(pooled.coverage.slide_ids, pooled.coverage.paths)):
            assert path == picked.set_index("slide_id").path[slide_id]
            with h5py.File(path, "r") as f:
                expected = reduce(f["features"][:])
            np.testing.assert_allclose(pooled.X[row], expected, rtol=1e-6, atol=1e-7, err_msg=f"{pooling} {slide_id}")

    # The pre-package pipeline's conch mean pool (float32 accumulation) agrees within float32 noise.
    pooled = pool.load_pooled(ENCODER, "mean")
    with h5py.File(OLD_MEANPOOL, "r") as f:
        old_ids = f["slide_ids"].asstr()[:]
        where = {s: i for i, s in enumerate(old_ids)}
        shared = [s for s in pooled.coverage.slide_ids if s in where]
        old_rows = f["embeddings"][sorted(where[s] for s in shared)]
    order = np.argsort([where[s] for s in shared])
    new_rows = pooled.X[pooled.coverage.rows(np.array(shared))][order]
    assert len(shared) >= 50
    np.testing.assert_allclose(new_rows, old_rows, rtol=1e-4, atol=1e-5)

    shard = pool._shard_path(ENCODER, 0)
    before = shard.stat()
    pool.run_shard(0, workers=2)
    assert "already pooled" in capsys.readouterr().out
    after = shard.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns), "rerun is a no-op"

    # export: one Lance dataset per encoder; embeddings.load returns exactly load_pooled's rows; a rerun keeps it.
    from pathomap import embeddings

    [path] = pool.export([ENCODER])
    assert path == tmp_path / f"embeddings/lance/{ENCODER}.lance"
    plan_rows = pool._read_plan().set_index("slide_id")
    for pooling in registry.POOLINGS:
        pooled = pool.load_pooled(ENCODER, pooling)
        for stage_dir in (None, tmp_path / "node_local"):
            emb = embeddings.load(ENCODER, pooling, stage_dir=stage_dir)
            np.testing.assert_array_equal(emb.X, pooled.X)
            assert emb.X.dtype == np.float32 and emb.slide_ids.tolist() == pooled.coverage.slide_ids.tolist()
        some = pooled.coverage.slide_ids[[5, 0, 3]]
        np.testing.assert_array_equal(embeddings.load(ENCODER, pooling, slide_ids=some).X, pooled.X[[5, 0, 3]])
    import lance

    rows = lance.dataset(str(path)).to_table(columns=["slide_id", "feature_path", "n_patches"]).to_pandas()
    assert rows.feature_path.tolist() == pooled.coverage.paths.tolist()
    assert rows.n_patches.tolist() == plan_rows.n_patches[rows.slide_id].tolist()
    with pytest.raises(KeyError, match="did not pool"):
        embeddings.load(ENCODER, "mean", slide_ids=["not-a-slide"])
    staged = list((tmp_path / "node_local").glob("*.lance"))
    assert len(staged) == 1, "staged once, reused"
    before = (path / "_versions").stat()
    pool.export([ENCODER])
    assert "up to date" in capsys.readouterr().out
    assert (path / "_versions").stat().st_ino == before.st_ino, "export rerun is a no-op"
    import pyarrow as pa
    import shutil

    shutil.rmtree(path)
    lance.write_dataset(pa.table({"slide_id": ["x"]}).replace_schema_metadata({"store_digest": "stale"}), str(path))
    pool.export([ENCODER])
    np.testing.assert_array_equal(embeddings.load(ENCODER, "mean").X, pool.load_pooled(ENCODER, "mean").X)
    assert not list((path.parent / ".trash").iterdir()), "stale export retired and deleted"


def test_killed_attempt_leaves_nothing_and_shows_in_status(tmp_path, monkeypatch, small_index):
    index_path, picked = small_index
    redirect(monkeypatch, tmp_path, index_path)
    _shards_of(monkeypatch, picked, 1)
    pool.plan()
    shard = pool._shard_path(ENCODER, 0)
    progress_dir = tmp_path / "embeddings" / ENCODER / "progress"

    attempt = (
        "from pathlib import Path\n"
        "from pathomap import pool, registry\n"
        f"registry.EMBEDDINGS = Path({str(tmp_path / 'embeddings')!r})\n"
        "pool.PROGRESS_EVERY_S = 0.0\n"
        "pool.run_shard(0, workers=1)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", attempt], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    deadline = time.time() + 180
    progress = None
    while time.time() < deadline:
        found = sorted(progress_dir.glob("shard_0000.*.json")) if progress_dir.exists() else []
        if found:
            progress = json.loads(found[0].read_text())
            if progress["slides_done"] >= 5:
                break
        time.sleep(0.2)
    os.killpg(proc.pid, signal.SIGKILL)
    log = proc.communicate()[0]
    assert progress and progress["slides_done"] >= 5 and not progress["finished"], log
    print("progress line of the killed attempt:", PROGRESS_LINE.findall(log)[-1])

    assert not shard.exists(), "a killed attempt leaves nothing at the final path"
    with pytest.raises(pool.PoolingIncomplete):
        pool.load_pooled(ENCODER, "mean")

    progress = json.loads(sorted(progress_dir.glob("shard_0000.*.json"))[0].read_text())
    running = _total(pool.status(now=progress["updated_at"] + 1))
    assert (running.running, running.done) == (1, 0)
    rate = progress["bytes_done"] / (progress["updated_at"] - progress["started_at"])
    expected_eta = (progress["bytes_total"] - progress["bytes_done"]) / rate
    assert running.mb_per_s == pytest.approx(rate / 1e6)
    assert abs(_seconds(running.eta) - expected_eta) <= 60, (running.eta, expected_eta)
    assert running.slides_done == progress["slides_done"]
    stalled = pool.status(now=progress["updated_at"] + pool.STALLED_AFTER_S + 1)
    assert _total(stalled).stalled == 1
    assert stalled.attrs["resubmit"] == f"{registry.SBATCH_CPU} --array=0%40 slurm/pool.sbatch"

    pool.run_shard(0, workers=2)
    assert pool.is_complete(ENCODER) and _total(pool.status()).done == 1


def test_existing_plan_is_not_silently_replaced(tmp_path, monkeypatch, small_index, capsys):
    index_path, picked = small_index
    redirect(monkeypatch, tmp_path, index_path)
    _shards_of(monkeypatch, picked, 5)
    first = pool.plan()
    dropped = picked.slide_id.iloc[5]
    changed = int(first.set_index("slide_id").array_index[dropped])
    unchanged = next(i for i in range(5) if i != changed)
    pool.run_shard(changed, workers=2)
    pool.run_shard(unchanged, workers=2)
    capsys.readouterr()

    index = pd.read_csv(index_path, dtype=str)
    index[index.slide_id != dropped].to_csv(index_path, index=False)
    plan_file = tmp_path / "embeddings/plan.parquet"
    before = plan_file.read_bytes()
    kept = pool.plan()
    out = capsys.readouterr().out
    assert "the feature index changed since" in out and "1 shards would change" in out
    assert "pool plan --replace" in out
    assert plan_file.read_bytes() == before and dropped in set(kept.slide_id)

    replaced = pool.plan(replace=True)
    assert "1 shards changed" in capsys.readouterr().out
    assert dropped not in set(replaced.slide_id)
    states = pool.status()
    assert (_total(states).done, _total(states).pending) == (1, 4)
    assert _array_indices(states.attrs["resubmit"]) == set(range(5)) - {unchanged}


def _array_indices(submit_line: str) -> set[int]:
    ranges = submit_line.split("--array=")[1].split("%")[0]
    out = set()
    for part in ranges.split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def _seconds(duration: str) -> float:
    """"1h05m" / "5m41s" / "12s" -> seconds."""
    h, m, s = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", duration).groups()
    return 3600 * int(h or 0) + 60 * int(m or 0) + int(s or 0)
