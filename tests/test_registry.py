"""The run space: which RunSpecs exist, how many, and the stain task's special rules."""
from __future__ import annotations

from collections import Counter

import pytest
from conftest import cases, synthetic_slides

from pathomap import probe, registry
from pathomap.registry import InvalidSpec, RunSpec


def test_invalid_combinations_raise():
    with pytest.raises(InvalidSpec, match="task organ does not run with organ=lung"):
        RunSpec("logreg", "conch_v15", "mean", "lung", "global", "he", "organ")
    with pytest.raises(InvalidSpec, match="task country does not run with organ=all, scope=KE"):
        RunSpec("logreg", "conch_v15", "mean", "all", "KE", "he", "country")
    with pytest.raises(InvalidSpec, match="encoder='gigapath'; choose from virchow2"):
        RunSpec("logreg", "gigapath", "mean", "all", "global", "he", "sex")
    with pytest.raises(InvalidSpec, match="scope='PK'"):
        RunSpec("logreg", "conch_v15", "mean", "all", "PK", "he", "sex")
    with pytest.raises(InvalidSpec):
        RunSpec("logreg", "conch_v15", "mean", "lung", "global", "he", "stain")


def test_stain_task_canonicalizes_to_all():
    spec = RunSpec("logreg", "virchow2", "max", "all", "KE", "he", "stain")
    assert spec.stain == "all"
    assert spec == RunSpec("logreg", "virchow2", "max", "all", "KE", "all", "stain")
    assert spec.key == "logreg/virchow2/max/all/KE/all/stain"
    assert RunSpec.from_key(spec.key) == spec
    assert RunSpec("logreg", "virchow2", "max", "all", "KE", "he", "sex").stain == "he"


def test_all_specs_count():
    """Per (method, encoder, pooling), with 5 organ choices x 8 scopes (global + 7 countries) x 2 stain filters:
    sex, age_group, scanner: 5 x 8 x 2 = 80 each        240
    country (global only):   5 x 1 x 2                  10
    organ (organ=all only):  1 x 8 x 2                  16
    stain (organ=all, stain collapsed to all): 1 x 8    8
                                                       274 runs
    x 3 methods x 7 encoders x 2 poolings = 11,508 runs. A unit (array task) is (encoder, pooling, organ,
    scope) with every method in it: 5 x 8 x 14 = 560 units of up to 3 x 11 runs."""
    specs = registry.all_specs()
    print(f"all_specs(): {len(specs):,} runs in {len({s.unit for s in specs})} units; per task {Counter(s.task for s in specs)}")
    assert len(specs) == 3 * 14 * 274 == 11508
    assert len({s.unit for s in specs}) == 14 * 40 == 560
    assert len({s.key for s in specs}) == len(specs)
    assert Counter(s.method for s in specs) == {"logreg": 3836, "ridge": 3836, "knn": 3836}
    per_task = Counter(s.task for s in specs)
    assert per_task == {"sex": 3360, "age_group": 3360, "scanner": 3360, "country": 420, "organ": 672, "stain": 336}
    units = [s.unit for s in specs]
    assert all(a <= b for a, b in zip(units, units[1:])), "a unit's runs are contiguous"
    assert max(Counter(units).values()) == 33

    subset = registry.all_specs(method=["logreg", "knn"], encoder=["conch_v15"], pooling=["max"], task=["stain", "organ"],
                                scope=["global"])
    assert [s.key for s in subset] == [
        "logreg/conch_v15/max/all/global/all/organ", "logreg/conch_v15/max/all/global/he/organ",
        "logreg/conch_v15/max/all/global/all/stain",
        "knn/conch_v15/max/all/global/all/organ", "knn/conch_v15/max/all/global/he/organ",
        "knn/conch_v15/max/all/global/all/stain",
    ]
    assert RunSpec.from_key("ridge/conch_v15/max/all/global/he/organ").method == "ridge"
    with pytest.raises(InvalidSpec, match="method='svm'"):
        RunSpec("svm", "conch_v15", "mean", "all", "global", "he", "sex")


def test_stain_task_ignores_the_organ_filter():
    rows = (cases(30, "he", stain_true="he", stain_pred="he", organ_label="liver", country="KE")
            + cases(30, "ihc", stain_true="ihc", stain_pred="ihc", country="KE")
            + cases(5, "other", stain_true="he", stain_pred="he", organ_label="other", country="KE"))
    table, coverage = synthetic_slides(rows)

    stain = probe.select(table, coverage, RunSpec("logreg", "conch_v15", "mean", "all", "global", "he", "stain"))
    assert stain.class_cases == {"he": 35, "ihc": 30}
    assert "organ" not in dict(stain.attrition)

    by_organ = probe.select(table, coverage, RunSpec("logreg", "conch_v15", "mean", "all", "global", "all", "organ"))
    assert isinstance(by_organ, probe.Skipped) and dict(by_organ.attrition)["organ"] == 30
