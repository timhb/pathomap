"""Scanner headers on real WSIs, and the slide table built from the real sources for the `world` subset."""
from __future__ import annotations

import pandas as pd
import pytest
from conftest import redirect

from pathomap import registry, slides

INVENTORY = registry.CHAMPS / "manifest/wsi_inventory.csv"
SCANNERS = {
    ".ndpi": {"Hamamatsu C13140", "Hamamatsu C13210"},
    ".svs": {"Aperio AT2", "Aperio SS7220", "Aperio HUC-SCANSCOPE"},
}
# The first WSI per (site, suffix) in the inventory, with the ID read by hand from its raw header
# (Make/Model tags for .ndpi, `ScanScope ID = ...` in the description for .svs).
FIRST_PER_SITE = {
    ("Bangladesh", ".ndpi"): "Hamamatsu C13140",
    ("Bangladesh", ".svs"): "Aperio AT2",
    ("Ethiopia", ".ndpi"): None,  # corrupt IFD: tifffile reports invalid tag offsets, Make/Model missing
    ("Ethiopia", ".svs"): "Aperio SS7220",
    ("Kenya", ".ndpi"): "Hamamatsu C13140",
    ("Kenya", ".svs"): "Aperio SS7220",
    ("Mali", ".ndpi"): "Hamamatsu C13140",
    ("Mali", ".svs"): "Aperio SS7220",
    ("Mozambique", ".ndpi"): "Hamamatsu C13140",
    ("Mozambique", ".svs"): "Aperio SS7220",
    ("Nigeria_Cross_River", ".ndpi"): "Hamamatsu C13140",
    ("Sierra_Leone", ".ndpi"): "Hamamatsu C13140",
    ("Sierra_Leone", ".svs"): "Aperio SS7220",
    ("South_Africa", ".ndpi"): "Hamamatsu C13210",
    ("South_Africa", ".svs"): "Aperio SS7220",
}


@pytest.fixture(scope="module")
def inventory() -> pd.DataFrame:
    inv = pd.read_csv(INVENTORY, dtype=str)
    return inv.assign(suffix=inv.wsi_path.str.extract(r"(\.[^.]+)$")[0])


def test_read_scanner_known_headers(inventory):
    first = inventory.groupby(["site", "suffix"]).wsi_path.first()
    got = {key: slides.read_scanner(registry.CHAMPS / path) for key, path in first.items()}
    assert got == FIRST_PER_SITE


def test_read_scanner_sample_across_sites(inventory):
    sample = pd.concat([g.sample(min(len(g), 4), random_state=0) for _, g in inventory.groupby(["site", "suffix"])])
    got = [slides.read_scanner(registry.CHAMPS / p) for p in sample.wsi_path]
    assert all(s is None or s in SCANNERS[suffix] for s, suffix in zip(got, sample.suffix)), set(got)
    assert sum(s is not None for s in got) >= 0.8 * len(got)
    print(pd.Series(got, dtype="string").fillna("unreadable").value_counts().to_dict())


def test_read_scanner_unreadable_header_is_none(tmp_path):
    for name in ("garbage.ndpi", "garbage.svs", "garbage.tif"):
        (tmp_path / name).write_bytes(b"II*\x00" + b"\xff" * 64)
        assert slides.read_scanner(tmp_path / name) is None, name
    assert slides.read_scanner(tmp_path / "absent.svs") is None


def test_slide_table_of_world(world, real_index):
    table = pd.read_parquet(registry.SLIDE_TABLE)
    subset = pd.read_csv(world / "feature_index.csv", dtype=str)
    assert dict(table.dtypes.astype(str)) == slides.COLUMNS
    assert table.slide_id.is_unique and table.slide_id.is_monotonic_increasing
    assert set(table.slide_id) == set(subset.slide_id) and len(table) == 170

    facts = subset.drop_duplicates("slide_id").set_index("slide_id")
    t = table.set_index("slide_id")
    for column in ("champs_deid", "case_id", "wsi_path"):
        assert t[column].tolist() == facts[column].loc[t.index].tolist(), column

    assert t.stain_true.value_counts().to_dict() == {"he": 140, "ihc": 30}
    assert (t.stain_pred[t.stain_true == "he"] == "he").mean() > 0.9
    assert t.sex[t.stain_true == "he"].value_counts().to_dict() == {"Female": 70, "Male": 70}
    assert t.organ_label[t.stain_true == "he"].isin(list(registry.ORGAN_OF_LABEL)).all()
    assert set(t.country.dropna()) <= {*registry.COUNTRIES, "NG", "PK"}
    readable = t.scanner.dropna()
    assert set(readable) <= SCANNERS[".ndpi"] | SCANNERS[".svs"] and len(readable) >= 0.9 * len(t)

    loaded = slides.load()
    lung = loaded.organ_label.isin(["left_lung", "right_lung"])
    assert lung.any() and (loaded.organ[lung] == "lung").all()
    assert loaded.organ[loaded.organ_label.isna() | (loaded.organ_label == "other")].isna().all()


@pytest.fixture
def two_slides(tmp_path, monkeypatch, real_index):
    """A valid two-slide feature index; each test below breaks one source."""
    rows = real_index[(real_index.encoder == "conch_v15") & real_index.refused.isna() & real_index.champs_deid.notna()]
    rows = rows.drop_duplicates("slide_id").head(2)
    path = tmp_path / "feature_index.csv"
    rows.to_csv(path, index=False)
    redirect(monkeypatch, tmp_path, path)
    return rows


def _fails_without_table(match: str) -> None:
    with pytest.raises(slides.SourceError, match=match):
        slides.build(workers=1)
    assert not registry.SLIDE_TABLE.exists()


def test_build_rejects_patient_conflict_across_encoders(two_slides, tmp_path):
    conflict = two_slides.iloc[[0]].assign(encoder="musk", champs_deid="another-patient")
    pd.concat([two_slides, conflict]).to_csv(registry.FEATURE_INDEX, index=False)
    _fails_without_table("different champs_deid, case_id or wsi_path across encoders")


def test_build_rejects_conflicting_organ_labels(two_slides, tmp_path, monkeypatch):
    sid = two_slides.slide_id.iloc[0]
    path = tmp_path / "slide_labels.parquet"
    pd.DataFrame({"slide_id": [sid, sid], "organ": ["liver", "left_lung"]}).to_parquet(path)
    monkeypatch.setattr(registry, "SLIDE_LABELS", path)
    _fails_without_table("conflicting organ labels")


def test_build_rejects_duplicate_stain_reference(two_slides, tmp_path, monkeypatch):
    sid = two_slides.slide_id.iloc[0]
    path = tmp_path / "reference.csv"
    pd.DataFrame({"slide_id": [sid, sid], "true_stain": ["he", "he"]}).to_csv(path, index=False)
    monkeypatch.setattr(registry, "STAIN_REFERENCE", path)
    _fails_without_table("duplicate slide_ids")


def test_build_rejects_duplicate_patients_in_demographics(two_slides, tmp_path, monkeypatch):
    deid = two_slides.champs_deid.iloc[0]
    path = tmp_path / "demographics.csv"
    pd.DataFrame({"champs_deid": [deid, deid], "site_iso_code": ["KE", "ZA"], "sex": ["Male", "Male"],
                  "age_group": ["Infant", "Infant"]}).to_csv(path, index=False)
    monkeypatch.setattr(registry, "DEMOGRAPHICS", path)
    _fails_without_table("duplicate champs_deid")
