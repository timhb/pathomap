"""The run space and where every input and output lives. Every list a contributor might extend is here, once.

Adding an encoder, pooling, organ group, country, stain filter or task is one entry in this file
(a probe method is also one record in methods.py).
Everything else derives from these tables: the CLI's choices (cli.py), RunSpec validation, the sweep
enumeration (`all_specs`), the manifest columns, which pooled datasets a shard must hold, and which
shards are stale after a pooling is added. Pure data plus small pure functions: no I/O at import.

Policy lives here, facts live in the slide table (slides.py). The table stores each slide's raw
`organ_label` (left_lung, cns_post, other, ...) and `ORGAN_OF_LABEL` turns it into a group at load
time, so changing a group never requires rebuilding the table.

Modules read paths as `registry.NAME` at call time, never `from registry import NAME`, so tests can
redirect every output by patching this module.
"""
from __future__ import annotations

import dataclasses
import itertools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]

# Inputs (read-only, owned by CHAMPS). The CHAMPS root is $PATHOMAP_CHAMPS, else data/champs in the repo
# (a symlink to the shared folder; git-ignored).
CHAMPS = Path(os.environ.get("PATHOMAP_CHAMPS") or REPO / "data" / "champs")
FEATURE_INDEX = CHAMPS / "manifest/feature_index.csv"  # one row per (slide, encoder); `path` -> patch .h5
SLIDE_LABELS = CHAMPS / "reports/derived/slide_labels.parquet"  # slide_id -> organ label
DEMOGRAPHICS = (
    CHAMPS / "level-2-deidentified-data/CHAMPS_de_identified_data/CHAMPS_deid_basic_demographics.csv"
)
STAIN_CLASSIFIER = CHAMPS / "models/classifiers/stain_virchow2_v1/stain_classifier_virchow2_v1.pkl"
STAIN_CLASSIFIER_INPUT = CHAMPS / "embeddings/virchow2_meanpool/slides.h5"  # what the classifier was fit on
STAIN_REFERENCE = CHAMPS / "models/classifiers/stain_virchow2_v1/stain_predictions_virchow2_v1.csv"

# Outputs (each path has exactly one owning module, named on the right)
EMBEDDINGS = REPO / "embeddings"  # pool.py: plan.parquet, <encoder>/shard_<k>.h5, <encoder>/progress/
SLIDE_TABLE = REPO / "metadata/slides.parquet"  # slides.py
PROBES = REPO / "results/probes"  # probe.py: one dir per RunSpec; sweep.py: summary.csv
REPORT = REPO / "results/report"  # report.py: index.html, one self-contained page over every run dir
SWEEPS = REPO / "results/sweeps"  # sweep.py: immutable manifests
LOGS = REPO / "logs"  # SLURM stdout; created by the commands that print sbatch lines

# The sbatch lines the commands print. The scripts name no account or partition: sbatch takes the
# account from $SBATCH_ACCOUNT, and the partition comes from these variables (see slurm/env.example.sh).
SBATCH_CPU = 'sbatch --partition="$PATHOMAP_CPU_PARTITION"'
SBATCH_GPU = 'sbatch --partition="$PATHOMAP_GPU_PARTITION"'

# Encoders: name -> patch feature dimension (checked against every .h5 a shard reads).
# Names match feature_index.encoder. A new encoder in the index is ignored until listed here.
ENCODERS: Mapping[str, int] = {
    "virchow2": 2560,
    "conch_v15": 768,
    "uni_v2": 1536,
    "hoptimus0": 1536,
    "hoptimus1": 1536,
    "resnet50": 1024,
    "musk": 1024,
}

# Poolings: name -> reducer over one slide's features [n_patches, dim] float32 -> [dim] float32.
# A shard reads each slide once and applies every reducer, and the name is the dataset name inside a
# shard file. Adding a pooling here makes every existing shard stale, so they are recomputed.
POOLINGS: Mapping[str, Callable[[np.ndarray], np.ndarray]] = {
    "mean": lambda features: features.mean(0, dtype=np.float64).astype(np.float32),
    "max": lambda features: features.max(0),
}

# Organs: group -> slide_labels.organ values in it. `other` and unlabeled slides are in no group and
# are never probed by an organ-filtered task. The choice `all` keeps every slide in any group.
ORGANS: Mapping[str, tuple[str, ...]] = {
    "lung": ("left_lung", "right_lung"),
    "liver": ("liver",),
    "cns": ("cns_post", "cns_trans"),
    "bone_marrow": ("bone_marrow",),
}
ALL_ORGANS = "all"
ORGAN_OF_LABEL: Mapping[str, str] = {label: group for group, labels in ORGANS.items() for label in labels}
ORGAN_CHOICES: Mapping[str, frozenset[str]] = {  # organ choice -> organ groups it keeps
    **{group: frozenset({group}) for group in ORGANS},
    ALL_ORGANS: frozenset(ORGANS),
}

# Scopes: `global`, or one country (demographics site_iso_code of the slide's case). PK has no
# featurized slides and NG has 5 cases, so neither is a scope; NG slides still count in `global`.
GLOBAL = "global"
COUNTRIES: tuple[str, ...] = ("BD", "ET", "KE", "ML", "MZ", "SL", "ZA")
SCOPES: tuple[str, ...] = (GLOBAL, *COUNTRIES)

# Stain filters: name -> predicted stains kept (slide table `stain_pred`); None keeps every slide,
# including slides with no prediction.
STAIN_FILTERS: Mapping[str, frozenset[str] | None] = {
    "he": frozenset({"he"}),
    "all": None,
}
NO_STAIN_FILTER = "all"

# Probe methods: the model fitted inside the shared nested CV. Each name has its record (grid, fit,
# predict) in methods.py, which imports torch, so this file lists only the names. `logreg` is the
# default of `pathomap probe`.
METHODS: tuple[str, ...] = ("logreg", "ridge", "knn")


@dataclass(frozen=True)
class Task:
    """What a probe predicts, and on which slices of the run space that question makes sense."""

    label: str
    """Slide-table column holding each slide's class (after `slides.load` derives `organ`)."""
    classes: tuple[str, ...] | None = None
    """Keep only slides with these labels. None keeps every observed label."""
    organs: frozenset[str] | None = None
    """Organ choices the task is defined for. None: every choice."""
    global_only: bool = False
    """The label is constant within one country, so the task only runs in the global scope."""
    stain_filtered: bool = True
    """False: the stain filter does not apply, and RunSpec canonicalizes `stain` to NO_STAIN_FILTER."""
    organ_filtered: bool = True
    """False: selection ignores the organ choice and keeps every slide with a label, whatever its
    organ label. The task's `organs` must then be {ALL_ORGANS}, so its run key says `all`."""

    def allows(self, organ: str, scope: str) -> bool:
        return (self.organs is None or organ in self.organs) and (scope == GLOBAL or not self.global_only)


TASKS: Mapping[str, Task] = {
    "sex": Task("sex", classes=("Male", "Female")),
    "age_group": Task("age_group"),
    "country": Task("country", global_only=True),
    "scanner": Task("scanner"),
    "organ": Task("organ", organs=frozenset({ALL_ORGANS})),
    # Every non-H&E reference slide lacks an organ label, so an organ filter would leave one class.
    "stain": Task("stain_true", organs=frozenset({ALL_ORGANS}), stain_filtered=False, organ_filtered=False),
}
assert all(t.organ_filtered or t.organs == {ALL_ORGANS} for t in TASKS.values())

MIN_CASES_PER_CLASS = 25
"""A class needs this many distinct cases (champs_deid) in a run's selection, or it is dropped and
recorded in the run's metrics.json. 25 = outer folds x inner folds: each outer test fold then expects
~5 cases of the class and each inner validation fold ~4, so stratified grouped splits keep every class
in every split (probe.cross_validate still checks that and skips the run if a split lacks a class).
This rule also removes NG (5 cases) from the country task, which used to be a hard-coded exclusion."""


class InvalidSpec(ValueError):
    pass


@dataclass(frozen=True)
class RunSpec:
    """One probe run. Constructing one validates it, so every RunSpec in the program is a legal run.

    Field order is the CLI flag order, the manifest column order and the run directory nesting:
    results/probes/<method>/<encoder>/<pooling>/<organ>/<scope>/<stain>/<task>/. For a task that ignores
    the stain filter, `stain` is canonicalized to NO_STAIN_FILTER, so one run has exactly one spec.
    """

    method: str
    encoder: str
    pooling: str
    organ: str
    scope: str
    stain: str
    task: str

    def __post_init__(self) -> None:
        for axis, choices in AXES.items():
            value = getattr(self, axis)
            if value not in choices:
                raise InvalidSpec(f"{axis}={value!r}; choose from {', '.join(choices)}")
        task = TASKS[self.task]
        if not task.allows(self.organ, self.scope):
            raise InvalidSpec(f"task {self.task} does not run with organ={self.organ}, scope={self.scope}")
        if not task.stain_filtered:
            object.__setattr__(self, "stain", NO_STAIN_FILTER)

    @property
    def key(self) -> str:
        """`<method>/<encoder>/<pooling>/<organ>/<scope>/<stain>/<task>`: the run id and its dir under PROBES."""
        return "/".join(getattr(self, axis) for axis in AXES)

    @property
    def unit(self) -> tuple[str, str, str, str]:
        """(encoder, pooling, organ, scope): the runs one sweep array task executes together, sharing
        one load of the pooled matrix and one CUDA context. Every method is in the same unit: ridge and
        kNN cost little next to logreg, so splitting them out would mostly add matrix loads."""
        return self.encoder, self.pooling, self.organ, self.scope

    @classmethod
    def from_key(cls, key: str) -> RunSpec:
        values = key.split("/")
        if len(values) != len(AXES):
            raise InvalidSpec(f"run key {key!r} needs {len(AXES)} parts: {'/'.join(AXES)}")
        return cls(*values)


AXES: Mapping[str, tuple[str, ...]] = {
    "method": METHODS,
    "encoder": tuple(ENCODERS),
    "pooling": tuple(POOLINGS),
    "organ": tuple(ORGAN_CHOICES),
    "scope": SCOPES,
    "stain": tuple(STAIN_FILTERS),
    "task": tuple(TASKS),
}
# The CLI builds its flags from AXES and RunSpec(**flags) consumes them: fail at import if they drift.
assert tuple(AXES) == tuple(f.name for f in dataclasses.fields(RunSpec))


def all_specs(**choices: Sequence[str]) -> list[RunSpec]:
    """Every legal RunSpec in the product of the chosen values (an axis left out means all of AXES).

    Disallowed (task, organ, scope) combinations are dropped, and canonicalization collapses the stain
    axis for tasks that ignore it, so the stain task appears once per unit, not once per filter.
    Ordered by unit, then method, task and stain, so a unit's runs are contiguous.
    """
    unknown = choices.keys() - AXES.keys()
    if unknown:
        raise InvalidSpec(f"unknown axes {sorted(unknown)}; axes are {', '.join(AXES)}")
    seen: dict[str, RunSpec] = {}
    for values in itertools.product(*(choices.get(axis) or AXES[axis] for axis in AXES)):
        raw = dict(zip(AXES, values))
        if raw["task"] in TASKS and not TASKS[raw["task"]].allows(raw["organ"], raw["scope"]):
            continue
        spec = RunSpec(**raw)
        seen.setdefault(spec.key, spec)
    return sorted(seen.values(), key=lambda s: (s.unit, METHODS.index(s.method), s.task, s.stain))
