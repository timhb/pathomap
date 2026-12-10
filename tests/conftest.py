"""Shared fixtures. Every test redirects registry output paths into a tmp dir; inputs stay the real
CHAMPS sources unless a test narrows the feature index to a small real subset.

`world` is a tiny real store: 170 conch_v15 slides (70 Male + 70 Female H&E cases with an organ
label, one slide per case, plus 30 IHC reference slides from other cases), pooled and with a slide
table built from the real sources, scanner headers included. Built once per session.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pathomap import pool, registry, slides
from pathomap.pool import Coverage

REAL_FEATURE_INDEX = registry.FEATURE_INDEX
WORLD_ENCODER = "conch_v15"


def redirect(mp: pytest.MonkeyPatch, root: Path, feature_index: Path | None = None) -> None:
    """Point every output of the package (and optionally the feature index) under `root`."""
    mp.setattr(registry, "REPO", root)
    mp.setattr(registry, "EMBEDDINGS", root / "embeddings")
    mp.setattr(registry, "SLIDE_TABLE", root / "metadata/slides.parquet")
    mp.setattr(registry, "PROBES", root / "results/probes")
    mp.setattr(registry, "REPORT", root / "results/report")
    mp.setattr(registry, "SWEEPS", root / "results/sweeps")
    mp.setattr(registry, "LOGS", root / "logs")
    if feature_index is not None:
        mp.setattr(registry, "FEATURE_INDEX", feature_index)


@pytest.fixture(scope="session")
def real_index() -> pd.DataFrame:
    return pd.read_csv(REAL_FEATURE_INDEX, dtype=str)


def _world_subset(index: pd.DataFrame) -> pd.DataFrame:
    usable = index[(index.encoder == WORLD_ENCODER) & index.refused.isna() & index.champs_deid.notna()]
    labels = pd.read_parquet(registry.SLIDE_LABELS, columns=["slide_id", "organ"]).drop_duplicates("slide_id")
    reference = pd.read_csv(registry.STAIN_REFERENCE, dtype=str, usecols=["slide_id", "true_stain"])
    sex = pd.read_csv(registry.DEMOGRAPHICS, dtype=str, usecols=["champs_deid", "sex"])
    c = (usable.drop_duplicates("slide_id").merge(labels, on="slide_id", how="left")
         .merge(reference, on="slide_id", how="left").merge(sex, on="champs_deid", how="left"))
    he = c[c.organ.isin(list(registry.ORGAN_OF_LABEL)) & (c.true_stain == "he") & c.sex.isin(["Male", "Female"])]
    he = he.drop_duplicates("champs_deid")
    picked = pd.concat([g.sample(70, random_state=0) for _, g in he.groupby("sex")])
    ihc = c[(c.true_stain == "ihc") & ~c.champs_deid.isin(picked.champs_deid)].drop_duplicates("champs_deid")
    ids = set(picked.slide_id) | set(ihc.sample(30, random_state=0).slide_id)
    return index[index.slide_id.isin(ids) & (index.encoder == WORLD_ENCODER)]


@pytest.fixture(scope="session")
def world_dir(tmp_path_factory, real_index) -> Path:
    root = tmp_path_factory.mktemp("world")
    _world_subset(real_index).to_csv(root / "feature_index.csv", index=False)
    with pytest.MonkeyPatch.context() as mp:
        redirect(mp, root, root / "feature_index.csv")
        planned = pool.plan()
        for i in sorted(planned.array_index.unique()):
            pool.run_shard(int(i), workers=2)
        slides.build(workers=2)
    return root


@pytest.fixture
def world(world_dir, tmp_path, monkeypatch) -> Path:
    """The session's pooled store and slide table as inputs; probes, sweeps and logs go to tmp_path."""
    redirect(monkeypatch, world_dir, world_dir / "feature_index.csv")
    monkeypatch.setattr(registry, "REPO", tmp_path)
    monkeypatch.setattr(registry, "PROBES", tmp_path / "results/probes")
    monkeypatch.setattr(registry, "REPORT", tmp_path / "results/report")
    monkeypatch.setattr(registry, "SWEEPS", tmp_path / "results/sweeps")
    monkeypatch.setattr(registry, "LOGS", tmp_path / "logs")
    return world_dir


def synthetic_slides(rows: list[dict]) -> tuple[pd.DataFrame, Coverage]:
    """A slide table as slides.load() returns it, from partial rows, and a Coverage pooling every slide.
    Unset columns are NA; `organ` is derived from organ_label as in slides.load()."""
    table = pd.DataFrame(rows).reindex(columns=list(slides.COLUMNS)).astype(slides.COLUMNS)
    table = table.sort_values("slide_id").reset_index(drop=True)
    table["organ"] = table.organ_label.map(registry.ORGAN_OF_LABEL).astype("string")
    ids = table.slide_id.to_numpy(dtype=str)
    return table, Coverage("conch_v15", ids, np.array([f"/features/{s}.h5" for s in ids]))


def cases(n: int, prefix: str, **columns) -> list[dict]:
    """n slides from n distinct cases, all with the given column values."""
    return [{"slide_id": f"{prefix}{i:03d}", "champs_deid": f"{prefix}-case{i:03d}", **columns} for i in range(n)]
