"""Pooled slide embeddings: shard the patch features over a SLURM array, read each slide once, apply
every pooling in registry.POOLINGS, and serve the result as one matrix per (encoder, pooling).

This module alone knows the files under registry.EMBEDDINGS:

    plan.parquet                                  which slide goes to which shard (owner: `plan`)
    <encoder>/shard_<k:04d>.h5                    one shard's pooled rows (owner: the attempt that
                                                  first finished shard k; never rewritten in place)
    <encoder>/progress/shard_<k:04d>.<attempt>.json
                                                  one attempt's progress (owner: that attempt only)
    lance/<encoder>.lance                         the encoder's pooled embeddings as one Lance dataset,
                                                  for downstream jobs (owner: `export`; read by
                                                  pathomap.embeddings, never by probes)

There is no merge step: the complete set of valid shards *is* the store, and
`load_pooled` concatenates them after checking them against the plan. A shard is valid when its
`plan_digest` attribute equals the digest of the plan's (slide_id, path) rows for that shard and it
holds every pooling in the registry. Validity is the only notion of "done", so re-planning, a crashed
attempt, a duplicate submission, a newer extraction of a slide or a newly registered pooling all
resolve the same way: invalid shards are redone.

Public surface: plan, run_shard, status, failed, is_complete, coverage, load_pooled, export, Coverage,
Pooled, PoolingIncomplete.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import multiprocessing
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from pathomap import files, registry

TARGET_SHARD_BYTES = 50 * 10**9
"""Shards are sized by bytes read, not slide count (virchow2 reads 26x more bytes per slide than
musk). At 50 GB the current feature index gives 227 shards over the 7 encoders. A crashed shard is
simply redone; there is no intra-shard checkpoint."""
PROGRESS_EVERY_S = 30.0
STALLED_AFTER_S = 300.0  # an unfinished attempt whose progress file is older than this is "stalled"
SUBMIT_CONCURRENCY = 40

PLAN_COLUMNS = {
    "array_index": "int32",  # SLURM_ARRAY_TASK_ID that pools this (encoder, shard); dense 0..S-1
    "encoder": "string",
    "shard": "int32",  # k within the encoder; file name shard_<k:04d>.h5
    "slide_id": "string",
    "path": "string",  # patch feature .h5 (newest usable extraction of this slide for this encoder)
    "n_patches": "int64",
    "nbytes": "int64",  # n_patches * dim * 4: what the shard will read for this slide
}
"""One row per (encoder, slide), sorted by array_index, slide_id. Deterministic in the feature index."""


@dataclass(frozen=True)
class Coverage:
    """Which slides an encoder pooled, and from which feature file. What a probe's selection and its
    fingerprint depend on; cheap to load (no matrix)."""

    encoder: str
    slide_ids: np.ndarray  # [n] str, sorted, unique
    paths: np.ndarray  # [n] str, the feature file each slide was pooled from

    def rows(self, slide_ids: np.ndarray) -> np.ndarray:
        """Row index of each given slide id. Raises KeyError naming ids this encoder did not pool."""
        idx = np.searchsorted(self.slide_ids, slide_ids).clip(max=max(len(self.slide_ids) - 1, 0))
        missing = self.slide_ids[idx] != slide_ids if len(self.slide_ids) else np.ones(len(slide_ids), bool)
        if missing.any():
            raise KeyError(f"{self.encoder} did not pool {np.asarray(slide_ids)[missing][:5].tolist()}")
        return idx


@dataclass(frozen=True)
class Pooled:
    """One (encoder, pooling) matrix over every slide the encoder pooled successfully."""

    coverage: Coverage
    pooling: str
    X: np.ndarray  # [n, ENCODERS[encoder]] float32; row i is coverage.slide_ids[i]


class PoolingIncomplete(RuntimeError):
    """Raised when a shard of the encoder is missing or stale; names the shards."""

    def __init__(self, encoder: str, missing: list[int], total: int):
        super().__init__(f"{encoder}: {len(missing)}/{total} shards not pooled yet (e.g. {missing[:5]})")
        self.encoder, self.missing, self.total = encoder, missing, total


@dataclass
class _Progress:
    """Contents of one attempt's progress JSON. Written only by that attempt."""

    encoder: str
    shard: int
    array_index: int
    attempt: str
    host: str
    slides_total: int
    bytes_total: int
    started_at: float
    updated_at: float
    slides_done: int = 0  # read, pooled or failed
    slides_failed: int = 0
    bytes_done: int = 0
    finished: bool = False


# Shard file layout (private to this module):
#   slide_ids   [m]      str      pooled slides, sorted
#   n_patches   [m]      int64
#   <pooling>   [m, d]   float32  one dataset per name in POOLINGS
#   failed_ids  [f]      str      slides whose features could not be read or had the wrong shape
#   failed_why  [f]      str      exception text per failed slide
#   attrs: encoder, shard, plan_digest, attempt, host, created_at


def plan(replace: bool = False) -> pd.DataFrame:
    """Write plan.parquet from the feature index if there is none (or `replace`), and print what to submit.

    An existing plan is never changed silently: SLURM maps array indices to shards through it, so a
    running pool array must keep seeing the plan it was submitted against. When the feature index has
    changed since, this says so and asks for `--replace` once no pool array is running. Replacing
    makes the shards whose rows changed invalid; nothing else needs cleaning.
    """
    new = _build_plan()
    path = _plan_path()
    old = _read_plan() if path.exists() else None
    if old is None or replace:
        if old is not None:
            print(f"replaced {path}: {_count_changed_shards(old, new)} shards changed and will be pooled again")
        files.replace_file(path, lambda tmp: new.to_parquet(tmp, index=False))
        current = new
    else:
        current = old
        changed = _count_changed_shards(old, new)
        if changed:
            print(
                f"the feature index changed since {path} was written: {changed} shards would change.\n"
                "Keeping the existing plan. Once no pool array is running: uv run pathomap pool plan --replace"
            )
    registry.LOGS.mkdir(parents=True, exist_ok=True)
    print(_plan_table(current))
    pending = _invalid_array_indices(current)
    print(f"submit from the repo root:  {_submit_line(pending)}" if pending else "every shard is pooled")
    return current


def run_shard(array_index: int, workers: int) -> None:
    """Pool one shard (the body of one SLURM array task). Idempotent: returns at once if already valid.

    Logs every PROGRESS_EVERY_S, to stdout (the SLURM log) and to this attempt's progress JSON:
        virchow2 shard 17 [array 162]: 312/861 slides (36%), 2 failed, 1.6 slides/s, 74 MB/s, ETA 5m41s
    A slide that fails is recorded in failed_ids, not retried: the shard still completes, so one
    corrupt file never blocks an encoder. `status` and `failed` report failed slides.
    """
    current = _read_plan()
    rows = current[current.array_index == array_index].reset_index(drop=True)
    if rows.empty:
        raise SystemExit(
            f"array index {array_index} is not in {_plan_path()} (0..{current.array_index.max()}); "
            "was the plan replaced after submission?"
        )
    encoder, shard = str(rows.encoder[0]), int(rows.shard[0])
    digest = _rows_digest(rows)
    name = f"{encoder} shard {shard} [array {array_index}]"
    final = _shard_path(encoder, shard)
    if _is_valid(_shard_info(final), digest):
        print(f"{name}: already pooled", flush=True)
        return

    now = time.time()
    progress = _Progress(
        encoder=encoder, shard=shard, array_index=array_index, attempt=_attempt_id(),
        host=socket.gethostname(), slides_total=len(rows), bytes_total=int(rows.nbytes.sum()),
        started_at=now, updated_at=now,
    )
    progress_path = _progress_dir(encoder) / f"shard_{shard:04d}.{progress.attempt}.json"
    files.replace_json(progress_path, dataclasses.asdict(progress))

    dim = registry.ENCODERS[encoder]
    pooled = {pooling: np.zeros((len(rows), dim), np.float32) for pooling in registry.POOLINGS}
    n_patches = np.zeros(len(rows), np.int64)
    failed: dict[int, str] = {}
    nbytes = rows.nbytes.to_numpy()
    last_log = 0.0
    # spawn, not fork: workers must not inherit HDF5 library state from a parent that opened shard files
    with multiprocessing.get_context("spawn").Pool(workers) as procs:
        work = procs.imap_unordered(functools.partial(_pool_slide, dim), enumerate(rows.path), chunksize=1)
        for i, result, n, error in work:
            if error is None:
                for pooling, vector in result.items():
                    pooled[pooling][i] = vector
                n_patches[i] = n
            else:
                failed[i] = error
            progress.slides_done += 1
            progress.slides_failed = len(failed)
            progress.bytes_done += int(nbytes[i])
            progress.updated_at = time.time()
            if progress.updated_at - last_log >= PROGRESS_EVERY_S:
                last_log = progress.updated_at
                print(f"{name}: {_progress_line(progress)}", flush=True)
                files.replace_json(progress_path, dataclasses.asdict(progress))

    won = _write_shard(final, rows, pooled, n_patches, failed, digest, progress.attempt)
    progress.finished, progress.updated_at = True, time.time()
    files.replace_json(progress_path, dataclasses.asdict(progress))
    print(f"{name}: {_progress_line(progress)}", flush=True)
    print(f"{name}: {'wrote' if won else 'another attempt already wrote'} {final}", flush=True)


def status(now: float | None = None) -> pd.DataFrame:
    """Print and return overall pooling progress, one row per encoder plus a total row. Reads files only.

    A shard is done if valid (the truth; progress files are advisory). Otherwise its newest attempt
    decides: running if unfinished and updated within STALLED_AFTER_S, stalled if unfinished and
    older (killed, OOM, timeout), pending if there is no attempt or the attempt finished without
    leaving a valid shard. The rate sums running attempts' bytes per second and the ETA divides the
    bytes left by it, so it assumes the current concurrency. df.attrs["resubmit"] holds the sbatch
    line for stalled + pending shards.
    """
    now = time.time() if now is None else now
    shards = _shards(_read_plan())
    attempts = _latest_attempts()
    rows = []
    for (encoder, shard), s in shards.iterrows():
        info = _shard_info(_shard_path(encoder, shard))
        latest = attempts.get((encoder, shard))
        row = {"encoder": encoder, "array_index": s.array_index, "slides": s.slides, "nbytes": s["nbytes"],
               "slides_done": 0, "slides_failed": 0, "bytes_done": 0, "rate": 0.0}
        if _is_valid(info, s.digest):
            row.update(state="done", slides_done=s.slides, slides_failed=info["n_failed"], bytes_done=s["nbytes"])
        elif latest and not latest["finished"] and now - latest["updated_at"] < STALLED_AFTER_S:
            elapsed = max(latest["updated_at"] - latest["started_at"], 1e-9)
            row.update(state="running", slides_done=latest["slides_done"], slides_failed=latest["slides_failed"],
                       bytes_done=latest["bytes_done"], rate=latest["bytes_done"] / elapsed)
        elif latest and not latest["finished"]:
            row.update(state="stalled")
        else:
            row.update(state="pending")
        rows.append(row)
    per_shard = pd.DataFrame(rows)
    table = pd.concat([
        _status_row(name, group) for name, group in per_shard.groupby("encoder", sort=False)
    ] + [_status_row("total", per_shard)], ignore_index=True)
    resubmit = sorted(per_shard.array_index[per_shard.state.isin(["stalled", "pending"])].tolist())
    table.attrs["resubmit"] = _submit_line(resubmit) if resubmit else None

    print(table.to_string(index=False, formatters={
        "slides": "{:,}".format, "slides_done": "{:,}".format, "tb": "{:.2f}".format,
        "tb_done": "{:.2f}".format, "mb_per_s": "{:,.0f}".format,
    }))
    n_failed = int(table.slides_failed.iloc[-1])
    if n_failed:
        print(f"{n_failed} slides failed to pool (uv run pathomap pool status --failed)")
    print(f"resubmit stalled+pending:  {table.attrs['resubmit']}" if resubmit else "nothing to resubmit")
    return table


def failed() -> pd.DataFrame:
    """Slides that failed to pool in valid shards: encoder, shard, slide_id, why."""
    frames = []
    for (encoder, shard), s in _shards(_read_plan()).iterrows():
        path = _shard_path(encoder, shard)
        if _is_valid(_shard_info(path), s.digest):
            with h5py.File(path, "r") as f:
                frames.append(pd.DataFrame({
                    "encoder": encoder, "shard": shard,
                    "slide_id": f["failed_ids"].asstr()[:], "why": f["failed_why"].asstr()[:],
                }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["encoder", "shard", "slide_id", "why"])


def is_complete(encoder: str) -> bool:
    """Every shard of the encoder is valid, so load_pooled will succeed. False without a plan."""
    if not _plan_path().exists():
        return False
    shards = _encoder_shards(encoder)
    return bool(len(shards)) and all(_is_valid(_shard_info(_shard_path(encoder, k)), d) for k, d in shards.items())


def coverage(encoder: str) -> Coverage:
    """Which slides the encoder pooled. Raises PoolingIncomplete if any shard is missing or stale."""
    ids, _ = _concat_shards(encoder, pooling=None)
    return _coverage(encoder, ids)


def load_pooled(encoder: str, pooling: str) -> Pooled:
    """Concatenate the encoder's shards into one matrix for `pooling`, sorted by slide id.

    Raises PoolingIncomplete if any shard is missing or stale, so a probe never runs on a partially
    pooled encoder. Failed slides are absent from the result.
    """
    ids, X = _concat_shards(encoder, pooling)
    order = np.argsort(ids)
    return Pooled(_coverage(encoder, ids[order]), pooling, X[order])


def lance_path(encoder: str) -> Path:
    return registry.EMBEDDINGS / "lance" / f"{encoder}.lance"


def export(encoders: list[str] | None = None) -> list[Path]:
    """Write EMBEDDINGS/lance/<encoder>.lance from the shards: one row per pooled slide, sorted by
    slide id, columns slide_id, feature_path, n_patches and one fixed-size float32 list column per
    pooling in registry.POOLINGS (mean, max). Schema metadata: encoder, dim, store_digest, created_at.

    The shards stay the store probes read; the Lance dataset is a derived copy for downstream jobs
    (pathomap.embeddings.load). A dataset whose store_digest matches the current shards is kept, a
    stale one is replaced (written under a temporary name, the old one retired, the new one
    published). With no encoders given, every completely pooled encoder is exported and the others
    are listed; a named encoder that is not complete raises PoolingIncomplete. Returns the paths.
    """
    import lance
    import pyarrow as pa

    if encoders is None:
        encoders = [e for e in registry.ENCODERS if is_complete(e)]
        waiting = [e for e in registry.ENCODERS if e not in encoders]
        if waiting:
            print(f"not completely pooled, not exported: {', '.join(waiting)}")
    out = []
    for encoder in encoders:
        final = lance_path(encoder)
        out.append(final)
        shards = _encoder_shards(encoder)
        digest = hashlib.sha256("\n".join([encoder, *shards.to_numpy(dtype=str)]).encode()).hexdigest()[:16]
        if final.exists() and lance.dataset(str(final)).schema.metadata.get(b"store_digest") == digest.encode():
            print(f"{final}: up to date", flush=True)
            continue
        t0 = time.time()
        dim = registry.ENCODERS[encoder]
        pooled = {pooling: load_pooled(encoder, pooling) for pooling in registry.POOLINGS}
        coverage = next(iter(pooled.values())).coverage
        current = _read_plan()
        n_patches = current[current.encoder == encoder].set_index("slide_id").n_patches.loc[coverage.slide_ids]
        columns = {
            "slide_id": pa.array(coverage.slide_ids, pa.string()),
            "feature_path": pa.array(coverage.paths, pa.string()),
            "n_patches": pa.array(n_patches.to_numpy(dtype=np.int64)),
            **{name: pa.FixedSizeListArray.from_arrays(pa.array(p.X.reshape(-1)), dim) for name, p in pooled.items()},
        }
        meta = {"encoder": encoder, "dim": str(dim), "store_digest": digest, "created_at": str(time.time())}
        table = pa.table(columns).replace_schema_metadata(meta)
        tmp = files.tmp_path(final)
        lance.write_dataset(table, str(tmp), mode="create")
        if final.exists():
            files.retire(final, final.parent / ".trash")
        if not files.publish_dir(tmp, final):
            print(f"{final}: another export published first", flush=True)
            continue
        size = sum(f.stat().st_size for f in final.rglob("*") if f.is_file())
        print(f"{final}: {len(coverage.slide_ids):,} slides x {dim}, {', '.join(pooled)} "
              f"({size / 1e9:.2f} GB) in {time.time() - t0:.0f}s", flush=True)
    return out


def _pool_slide(dim: int, item: tuple[int, str]) -> tuple[int, dict[str, np.ndarray] | None, int, str | None]:
    """Worker: read one slide's features once and apply every pooling. Never raises.

    Whole-slide reads: the largest slide is 70k patches x 2560 x 4 B = 718 MB, so 8 workers stay under
    ~8 GB. The files are 1-row-chunked and uncompressed; a raw byte-span reader was measured and was
    not faster than h5py, so throughput comes from more processes.
    """
    i, path = item
    try:
        with h5py.File(path, "r") as f:
            features = f["features"][:]
        if features.ndim != 2 or len(features) == 0 or features.shape[1] != dim:
            raise ValueError(f"features shape {features.shape}, expected [n > 0, {dim}]")
        return i, {name: reduce(features) for name, reduce in registry.POOLINGS.items()}, len(features), None
    except Exception as e:
        return i, None, 0, f"{type(e).__name__}: {e}"


def _build_plan() -> pd.DataFrame:
    index = pd.read_csv(
        registry.FEATURE_INDEX, dtype=str, usecols=["slide_id", "encoder", "path", "timestamp", "n_patches", "refused"]
    )
    unknown = sorted(set(index.encoder.dropna()) - set(registry.ENCODERS))
    if unknown:
        print(f"encoders in the feature index but not in registry.ENCODERS (not pooled): {', '.join(unknown)}")
    usable = index[index.refused.isna() & index.encoder.isin(list(registry.ENCODERS))]
    # Re-run folders hold the same slide twice; keep the newest extraction, as meanpool_embeddings.py did.
    usable = usable.sort_values(["timestamp", "path"]).drop_duplicates(["encoder", "slide_id"], keep="last")
    df = pd.DataFrame({
        "encoder": usable.encoder.to_numpy(),
        "slide_id": usable.slide_id.to_numpy(),
        "path": usable.path.to_numpy(),
        "n_patches": usable.n_patches.astype(float).astype("int64").to_numpy(),
    })
    df["nbytes"] = df.n_patches * df.encoder.map(registry.ENCODERS).astype("int64") * 4
    totals = df.groupby("encoder").nbytes.sum().sort_values(kind="stable")
    n_shards = {encoder: max(1, math.ceil(total / TARGET_SHARD_BYTES)) for encoder, total in totals.items()}
    # Hash, not stride: a slide added to the index moves only itself, not every later slide.
    df["shard"] = [_stable_hash(s) % n_shards[e] for e, s in zip(df.encoder, df.slide_id)]
    # Array indices run from the smallest encoder to the largest: SLURM starts low indices first, so the
    # small encoders are complete, and can be probed, long before virchow2.
    rank = {encoder: i for i, encoder in enumerate(totals.index)}
    df["_rank"] = df.encoder.map(rank)
    pairs = df[["_rank", "shard"]].drop_duplicates().sort_values(["_rank", "shard"])
    pairs["array_index"] = np.arange(len(pairs))
    df = df.merge(pairs, on=["_rank", "shard"]).sort_values(["array_index", "slide_id"])
    return df[list(PLAN_COLUMNS)].astype(PLAN_COLUMNS).reset_index(drop=True)


def _plan_path() -> Path:
    return registry.EMBEDDINGS / "plan.parquet"


def _read_plan() -> pd.DataFrame:
    path = _plan_path()
    if not path.exists():
        raise SystemExit(f"no pooling plan at {path}: run `uv run pathomap pool plan` first")
    return pd.read_parquet(path).astype(PLAN_COLUMNS)


def _stable_hash(slide_id: str) -> int:
    """Same value in every process and Python version, unlike hash()."""
    return int(hashlib.sha1(slide_id.encode()).hexdigest()[:8], 16)


def _rows_digest(rows: pd.DataFrame) -> str:
    """Digest of a shard's planned (slide_id, path) rows: what a valid shard file must have pooled."""
    lines = sorted(f"{s}\t{p}" for s, p in zip(rows.slide_id, rows.path))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def _shards(current: pd.DataFrame) -> pd.DataFrame:
    """One row per (encoder, shard) in plan order: array_index, slides, nbytes, digest."""
    groups = current.groupby(["encoder", "shard"], sort=False)
    out = groups.agg(array_index=("array_index", "first"), slides=("slide_id", "size"), nbytes=("nbytes", "sum"))
    out["digest"] = [_rows_digest(rows) for _, rows in groups]
    return out


def _encoder_shards(encoder: str) -> pd.Series:
    """shard -> digest for one encoder; empty if the encoder is not in the plan."""
    current = _read_plan()
    return _shards(current[current.encoder == encoder]).droplevel("encoder").digest


def _shard_path(encoder: str, shard: int) -> Path:
    return registry.EMBEDDINGS / encoder / f"shard_{shard:04d}.h5"


def _progress_dir(encoder: str) -> Path:
    return registry.EMBEDDINGS / encoder / "progress"


def _shard_info(path: Path) -> dict | None:
    """What validity needs from a shard file, or None if there is none."""
    if not path.exists():
        return None
    with h5py.File(path, "r") as f:
        return {"plan_digest": f.attrs.get("plan_digest"), "poolings": set(f.keys()), "n_failed": len(f["failed_ids"])}


def _is_valid(info: dict | None, digest: str) -> bool:
    return info is not None and info["plan_digest"] == digest and set(registry.POOLINGS) <= info["poolings"]


def _invalid_array_indices(current: pd.DataFrame) -> list[int]:
    shards = _shards(current)
    return sorted(
        int(s.array_index) for (encoder, shard), s in shards.iterrows()
        if not _is_valid(_shard_info(_shard_path(encoder, shard)), s.digest)
    )


def _count_changed_shards(old: pd.DataFrame, new: pd.DataFrame) -> int:
    a, b = _shards(old).digest.to_dict(), _shards(new).digest.to_dict()
    return sum(a.get(key) != b.get(key) for key in a.keys() | b.keys())


def _concat_shards(encoder: str, pooling: str | None) -> tuple[np.ndarray, np.ndarray | None]:
    shards = _encoder_shards(encoder)
    infos = {k: _shard_info(_shard_path(encoder, k)) for k in shards.index}
    missing = [int(k) for k, d in shards.items() if not _is_valid(infos[k], d)]
    if missing or not len(shards):
        raise PoolingIncomplete(encoder, missing, len(shards))
    ids, X = [], []
    for k in shards.index:
        with h5py.File(_shard_path(encoder, k), "r") as f:
            ids.append(f["slide_ids"].asstr()[:])
            if pooling is not None:
                X.append(f[pooling][:])
    return np.concatenate(ids).astype(str), (np.concatenate(X) if pooling is not None else None)


def _coverage(encoder: str, ids: np.ndarray) -> Coverage:
    ids = np.sort(ids)
    current = _read_plan()
    paths = current[current.encoder == encoder].set_index("slide_id").path
    return Coverage(encoder, ids, paths.loc[ids].to_numpy(dtype=str))


def _write_shard(final: Path, rows: pd.DataFrame, pooled: dict[str, np.ndarray], n_patches: np.ndarray,
                 failed: dict[int, str], digest: str, attempt: str) -> bool:
    """Write the shard layout above to a temporary file and publish it. A stale file at `final` is
    retired first. False if another attempt published a valid shard first (pooling is deterministic,
    so its file is equivalent)."""
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = files.tmp_path(final)
    ok = np.array([i not in failed for i in range(len(rows))], dtype=bool)
    with h5py.File(tmp, "w") as f:
        _strings(f, "slide_ids", rows.slide_id.to_numpy()[ok])
        f["n_patches"] = n_patches[ok]
        for name, X in pooled.items():
            f[name] = X[ok]
        _strings(f, "failed_ids", [rows.slide_id[i] for i in sorted(failed)])
        _strings(f, "failed_why", [failed[i] for i in sorted(failed)])
        f.attrs.update(encoder=str(rows.encoder[0]), shard=int(rows.shard[0]), plan_digest=digest,
                       attempt=attempt, host=socket.gethostname(), created_at=time.time())
    if final.exists() and not _is_valid(_shard_info(final), digest):
        files.retire(final, final.parent / ".trash")
    return files.publish_file(tmp, final)


def _strings(f: h5py.File, name: str, values) -> None:
    f.create_dataset(name, data=np.array(list(values), dtype=object), dtype=h5py.string_dtype())


def _attempt_id() -> str:
    """Unique per process: SLURM ids alone repeat for job steps, requeues and shells inside an allocation."""
    if "SLURM_ARRAY_JOB_ID" in os.environ:
        job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    else:
        job = os.environ.get("SLURM_JOB_ID", "local")
    return f"{job}-{socket.gethostname()}-{os.getpid()}"


def _latest_attempts() -> dict[tuple[str, int], dict]:
    """(encoder, shard) -> the progress JSON with the newest updated_at."""
    latest: dict[tuple[str, int], dict] = {}
    for path in registry.EMBEDDINGS.glob("*/progress/shard_*.json"):
        try:
            p = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        key = (p["encoder"], int(p["shard"]))
        if key not in latest or p["updated_at"] > latest[key]["updated_at"]:
            latest[key] = p
    return latest


def _progress_line(p: _Progress) -> str:
    elapsed = max(p.updated_at - p.started_at, 1e-9)
    rate = p.bytes_done / elapsed
    eta = (p.bytes_total - p.bytes_done) / rate if rate > 0 else math.inf
    return (
        f"{p.slides_done:,}/{p.slides_total:,} slides ({100 * p.slides_done / max(p.slides_total, 1):.0f}%), "
        f"{p.slides_failed} failed, {p.slides_done / elapsed:.1f} slides/s, {rate / 1e6:.0f} MB/s, "
        f"ETA {_duration(eta)}"
    )


def _status_row(name: str, shards: pd.DataFrame) -> pd.DataFrame:
    count = shards.state.value_counts()
    rate = shards.rate.sum()
    left = shards.nbytes.sum() - shards.bytes_done.sum()
    return pd.DataFrame([{
        "encoder": name,
        "shards": len(shards),
        **{state: int(count.get(state, 0)) for state in ("done", "running", "stalled", "pending")},
        "slides": int(shards.slides.sum()),
        "slides_done": int(shards.slides_done.sum()),
        "slides_failed": int(shards.slides_failed.sum()),
        "tb": shards.nbytes.sum() / 1e12,
        "tb_done": shards.bytes_done.sum() / 1e12,
        "mb_per_s": rate / 1e6,
        "eta": _duration(left / rate) if rate > 0 else ("-" if left else "0s"),
    }])


def _plan_table(current: pd.DataFrame) -> str:
    shards = _shards(current)
    valid = pd.Series(
        [_is_valid(_shard_info(_shard_path(e, k)), s.digest) for (e, k), s in shards.iterrows()], index=shards.index
    )
    rows = []
    for encoder, s in shards.groupby(level="encoder", sort=False):
        rows.append({
            "encoder": encoder,
            "slides": f"{int(s.slides.sum()):,}",
            "TB": f"{s.nbytes.sum() / 1e12:.2f}",
            "shards": len(s),
            "array": f"{s.array_index.min()}-{s.array_index.max()}",
            "pooled": f"{int(valid[encoder].sum())}/{len(s)}",
        })
    return pd.DataFrame(rows).to_string(index=False)


def _submit_line(array_indices: list[int], concurrency: int = SUBMIT_CONCURRENCY) -> str:
    """`<SBATCH_CPU> --array=<compressed ranges>%<concurrency> slurm/pool.sbatch`, e.g. --array=0-3,17,40-81%40."""
    return f"{registry.SBATCH_CPU} --array={_compress_ranges(array_indices)}%{concurrency} slurm/pool.sbatch"


def _compress_ranges(values: list[int]) -> str:
    """[0, 1, 2, 3, 17, 40, 41] -> "0-3,17,40-41"."""
    parts, values = [], sorted(set(values))
    start = prev = values[0]
    for v in values[1:] + [None]:
        if v is not None and v == prev + 1:
            prev = v
            continue
        parts.append(f"{start}-{prev}" if prev > start else f"{start}")
        if v is not None:
            start = prev = v
    return ",".join(parts)


def _duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "-"
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")
