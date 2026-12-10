"""Load pooled slide embeddings in a downstream job, from the Lance datasets `pathomap pool export` writes.

    from pathomap import embeddings
    emb = embeddings.load("virchow2", "mean", with_slides=True, stage_dir=embeddings.node_local_dir())
    emb.X           # [n, 2560] float32, row i is emb.slide_ids[i]
    emb.slides      # the slide table rows for the same slides, in the same order (organ, stain, sex, ...)

Reads only the requested pooling column, so loading `mean` never touches `max`. Imports neither torch
nor the probe code. `stage_dir` copies the dataset once to node-local disk and reads it from there,
which keeps many concurrent jobs off the shared filesystem; the copy is keyed by the dataset's
store_digest, so a re-export is staged again and a current copy is reused.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pathomap import files, pool, registry


@dataclass(frozen=True)
class Embeddings:
    encoder: str
    pooling: str
    slide_ids: np.ndarray  # [n] str
    X: np.ndarray  # [n, dim] float32; row i is slide_ids[i]
    slides: pd.DataFrame | None  # slide table rows aligned with X (with_slides=True), else None


def load(encoder: str, pooling: str, slide_ids=None, with_slides: bool = False,
         stage_dir: Path | str | None = None) -> Embeddings:
    """One encoder's pooled embeddings for `pooling` (mean or max).

    slide_ids: rows to return, in that order; a KeyError names ids the encoder did not pool. Default:
    every pooled slide, sorted by slide id. with_slides: also return the slide table (metadata/
    slides.parquet, with the organ group column) aligned with X; slides missing from it get NA.
    stage_dir: copy the dataset there first (see stage) and read the copy.
    """
    import lance

    if encoder not in registry.ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}; one of {', '.join(registry.ENCODERS)}")
    if pooling not in registry.POOLINGS:
        raise ValueError(f"unknown pooling {pooling!r}; one of {', '.join(registry.POOLINGS)}")
    path = stage(encoder, stage_dir) if stage_dir is not None else _exported(encoder)
    table = lance.dataset(str(path)).to_table(columns=["slide_id", pooling])
    ids = table.column("slide_id").to_numpy(zero_copy_only=False).astype(str)
    column = table.column(pooling).combine_chunks()
    X = column.flatten().to_numpy().reshape(len(column), -1)
    if slide_ids is not None:
        wanted = np.asarray(slide_ids, dtype=str)
        row = pd.Series(np.arange(len(ids)), index=ids).reindex(wanted)
        if row.isna().any():
            raise KeyError(f"{encoder} did not pool {row.index[row.isna()][:5].tolist()} "
                           f"({int(row.isna().sum())} of {len(wanted)} requested)")
        ids, X = wanted, X[row.to_numpy(dtype=np.int64)]
    meta = None
    if with_slides:
        from pathomap import slides

        meta = slides.load().set_index("slide_id").reindex(ids).reset_index()
    return Embeddings(encoder, pooling, ids, X, meta)


def stage(encoder: str, stage_dir: Path | str) -> Path:
    """Copy the encoder's Lance dataset to `<stage_dir>/<encoder>-<store_digest>.lance` unless that copy
    exists, and return the copy's path. Safe when several jobs on one node stage at once: each copies
    under a private name and the first to finish publishes."""
    import lance

    source = _exported(encoder)
    digest = lance.dataset(str(source)).schema.metadata[b"store_digest"].decode()
    final = Path(stage_dir) / f"{encoder}-{digest}.lance"
    if not final.exists():
        tmp = files.tmp_path(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, tmp)
        files.publish_dir(tmp, final)
    return final


def node_local_dir() -> Path:
    """$TMPDIR when the job has one, else /tmp/<user>/pathomap: local disk on the compute node."""
    return Path(os.environ.get("TMPDIR") or f"/tmp/{os.environ.get('USER', 'user')}") / "pathomap"


def _exported(encoder: str) -> Path:
    path = pool.lance_path(encoder)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run `uv run pathomap pool export --encoder {encoder}`")
    return path
