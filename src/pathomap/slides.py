"""The slide table: one row per slide that has usable features for any registered encoder, holding
every per-slide fact a probe filters or labels on. Encoder-independent: probes join it to pooled
embeddings by slide_id, so organ, stain and demographics are never copied next to embeddings.

Owns registry.SLIDE_TABLE. `build` rewrites it from the CHAMPS sources (deterministic; rerun = same
table). It holds facts only. Policy (organ groups, label filters, minimum cases) is in registry.py and
is applied by probe.select, so changing policy never requires a rebuild.

`build` runs as one CPU SLURM job (slurm/slides.sbatch): reading ~70k WSI headers for the scanner
dominates, so it runs on a process pool. It does not depend on pooling.
"""
from __future__ import annotations

import logging
import multiprocessing
import re
import time
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import tifffile

from pathomap import files, registry

COLUMNS: dict[str, str] = {
    "slide_id": "string",  # unique key
    "champs_deid": "string",  # patient (CV group); NA for ~13k slides, which are never probed
    "case_id": "string",
    "wsi_path": "string",  # relative to registry.CHAMPS
    "organ_label": "string",  # slide_labels.organ (right_lung, ..., other); NA when unlabeled
    "stain_pred": "string",  # stain_virchow2_v1 on CHAMPS' virchow2 mean pool; NA for slides not in it
    "stain_confidence": "float64",
    "stain_true": "string",  # reference stain; NA for slides without one
    "scanner": "string",  # from the WSI header, e.g. "Hamamatsu C13140", "Aperio AT2"; NA if unreadable
    "country": "string",  # demographics site_iso_code of the case
    "sex": "string",
    "age_group": "string",
}
PROGRESS_EVERY_S = 30.0


class SourceError(ValueError):
    """A CHAMPS source violates an assumption the slide table relies on."""


def build(workers: int) -> pd.DataFrame:
    """Rebuild the slide table from the CHAMPS sources, publish it, print a summary and return it.

    Validates at this boundary, before the slow stain prediction and header reads, so probe code can
    trust the table:
      - feature index: per slide_id, champs_deid / case_id / wsi_path agree across encoders
      - slide_labels: duplicate slide_ids carry the same organ
      - demographics: one row per champs_deid
      - stain reference: unique slide_id
      - countries outside registry.COUNTRIES and organ labels in neither ORGANS nor {"other"} are
        printed, so a registry gap is visible
    """
    t0 = time.time()
    table = _slides_from_feature_index()
    labels, reference, demographics = _organ_labels(), _stain_reference(), _demographics()
    table = (
        table.merge(labels, on="slide_id", how="left", validate="one_to_one")
        .merge(reference, on="slide_id", how="left", validate="one_to_one")
        .merge(_predict_stain(), on="slide_id", how="left", validate="one_to_one")
        .merge(demographics, on="champs_deid", how="left", validate="many_to_one")
    )
    table["scanner"] = _read_scanners(table.wsi_path, workers).to_numpy()
    table = table[list(COLUMNS)].astype(COLUMNS).sort_values("slide_id").reset_index(drop=True)
    files.replace_file(registry.SLIDE_TABLE, lambda tmp: table.to_parquet(tmp, index=False))
    _print_summary(table, time.time() - t0)
    return table


def load() -> pd.DataFrame:
    """The slide table plus the derived column `organ` (group via registry.ORGAN_OF_LABEL, NA for
    `other` and unlabeled slides). The only place the group mapping is applied."""
    table = pd.read_parquet(registry.SLIDE_TABLE)
    table["organ"] = table.organ_label.map(registry.ORGAN_OF_LABEL).astype("string")
    return table


def read_scanner(wsi: Path) -> str | None:
    """Scanner of one WSI from its first TIFF page, by file suffix (see _SCANNER_READERS).

    Returns None when the header is unreadable or lacks the field (some Ethiopia .ndpi files have
    corrupt IFDs, so Make/Model are missing). Those slides are NA in the table and therefore excluded
    from the scanner task only.
    """
    reader = _SCANNER_READERS.get(Path(wsi).suffix.lower())
    if reader is None:
        return None
    try:
        with tifffile.TiffFile(wsi) as tif:
            return reader(tif.pages[0])
    except Exception:
        return None


def _hamamatsu(page) -> str | None:
    """.ndpi: f"{Make} {Model}" tags, e.g. "Hamamatsu C13140" or "Hamamatsu C13210"."""
    make, model = page.tags.get("Make"), page.tags.get("Model")
    if make is None or model is None:
        return None
    return f"{str(make.value).strip()} {str(model.value).strip()}"


def _aperio(page) -> str | None:
    """.svs: "Aperio " + the `ScanScope ID = ...` field of the description (AT2, SS7220, HUC-SCANSCOPE)."""
    match = re.search(r"ScanScope ID\s*=\s*([^|\r\n]+)", page.description or "")
    return f"Aperio {match.group(1).strip()}" if match else None


_SCANNER_READERS = {".ndpi": _hamamatsu, ".svs": _aperio}
"""Suffix -> reader. A new WSI format is one entry here; an unknown suffix yields None."""


def _slides_from_feature_index() -> pd.DataFrame:
    index = pd.read_csv(
        registry.FEATURE_INDEX, dtype=str, usecols=["slide_id", "encoder", "refused", "champs_deid", "case_id", "wsi_path"]
    )
    usable = index[index.refused.isna() & index.encoder.isin(list(registry.ENCODERS))]
    per_slide = usable.groupby("slide_id")[["champs_deid", "case_id", "wsi_path"]]
    conflicting = per_slide.nunique(dropna=False).max(axis=1) > 1
    if conflicting.any():
        raise SourceError(
            f"{registry.FEATURE_INDEX}: {conflicting.sum()} slides have different champs_deid, case_id or "
            f"wsi_path across encoders, e.g. {conflicting[conflicting].index[:5].tolist()}"
        )
    return per_slide.first().reset_index()


def _organ_labels() -> pd.DataFrame:
    labels = pd.read_parquet(registry.SLIDE_LABELS, columns=["slide_id", "organ"]).dropna(subset=["slide_id"])
    disagree = labels.groupby("slide_id").organ.nunique(dropna=False) > 1
    if disagree.any():
        raise SourceError(
            f"{registry.SLIDE_LABELS}: {disagree.sum()} slides have conflicting organ labels, "
            f"e.g. {disagree[disagree].index[:5].tolist()}"
        )
    return labels.drop_duplicates("slide_id").rename(columns={"organ": "organ_label"})


def _predict_stain() -> pd.DataFrame:
    """slide_id, stain_pred, stain_confidence: the stain_virchow2_v1 classifier (scaler + clf) applied
    to registry.STAIN_CLASSIFIER_INPUT, exactly as add_slide_metadata.py did."""
    model = joblib.load(registry.STAIN_CLASSIFIER)
    with h5py.File(registry.STAIN_CLASSIFIER_INPUT, "r") as f:
        embeddings = f["embeddings"][:]
        slide_ids = f["slide_ids"].asstr()[:]
    proba = model["clf"].predict_proba(model["scaler"].transform(embeddings))
    stain = pd.DataFrame({
        "slide_id": slide_ids,
        "stain_pred": np.asarray(model["clf"].classes_)[proba.argmax(1)],
        "stain_confidence": proba.max(1),
    })
    return stain.drop_duplicates("slide_id")


def _stain_reference() -> pd.DataFrame:
    reference = pd.read_csv(registry.STAIN_REFERENCE, dtype=str, usecols=["slide_id", "true_stain"])
    duplicated = reference.slide_id[reference.slide_id.duplicated()]
    if len(duplicated):
        raise SourceError(f"{registry.STAIN_REFERENCE}: duplicate slide_ids, e.g. {duplicated[:5].tolist()}")
    return reference.rename(columns={"true_stain": "stain_true"})


def _demographics() -> pd.DataFrame:
    demographics = pd.read_csv(
        registry.DEMOGRAPHICS, dtype=str, usecols=["champs_deid", "site_iso_code", "sex", "age_group"]
    )
    demographics = demographics.dropna(subset=["champs_deid"])
    duplicated = demographics.champs_deid[demographics.champs_deid.duplicated()]
    if len(duplicated):
        raise SourceError(f"{registry.DEMOGRAPHICS}: duplicate champs_deid, e.g. {duplicated[:5].tolist()}")
    return demographics.rename(columns={"site_iso_code": "country"})


def _read_scanners(wsi_paths: pd.Series, workers: int) -> pd.Series:
    """read_scanner over all paths with a process pool (threads measured 3x slower: tifffile parses
    IFDs in Python under the GIL). Logs done/total, rate and ETA every PROGRESS_EVERY_S."""
    paths = [registry.CHAMPS / p for p in wsi_paths]
    scanners: list[str | None] = [None] * len(paths)
    t0 = last = time.time()
    with multiprocessing.get_context("spawn").Pool(workers, initializer=_quiet_tifffile) as procs:
        for done, (i, scanner) in enumerate(procs.imap_unordered(_read_one, enumerate(paths), chunksize=16), 1):
            scanners[i] = scanner
            now = time.time()
            if now - last >= PROGRESS_EVERY_S or done == len(paths):
                last = now
                rate = done / max(now - t0, 1e-9)
                print(f"scanner headers: {done:,}/{len(paths):,}, {rate:.0f}/s, ETA {(len(paths) - done) / rate:.0f}s",
                      flush=True)
    return pd.Series(scanners, index=wsi_paths.index, dtype="string")


def _read_one(item: tuple[int, Path]) -> tuple[int, str | None]:
    i, path = item
    return i, read_scanner(path)


def _quiet_tifffile() -> None:
    # tifffile logs every corrupt IFD tag; read_scanner already turns those files into None.
    logging.getLogger("tifffile").setLevel(logging.CRITICAL)


def _print_summary(table: pd.DataFrame, elapsed: float) -> None:
    with_case = table.champs_deid.notna()
    organ = table.organ_label.map(registry.ORGAN_OF_LABEL)
    print(f"wrote {registry.SLIDE_TABLE}: {len(table):,} slides, {with_case.sum():,} with champs_deid ({elapsed:.0f}s)")
    print("organ group:", organ.fillna("none").value_counts().to_dict())
    print("stain_pred:", table.stain_pred.fillna("NA").value_counts().to_dict())
    print("scanner:", table.scanner.fillna("unreadable").value_counts().to_dict())
    unknown_labels = sorted(set(table.organ_label.dropna()) - set(registry.ORGAN_OF_LABEL) - {"other"})
    if unknown_labels:
        print(f"organ labels in no registry.ORGANS group: {unknown_labels}")
    outside = table[with_case & ~table.country.isin(registry.COUNTRIES)]
    if len(outside):
        cases = outside.groupby(outside.country.fillna("no demographics")).champs_deid.nunique().to_dict()
        print(f"cases outside registry.COUNTRIES (probed in the global scope only): {cases}")
