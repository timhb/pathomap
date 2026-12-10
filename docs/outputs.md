# Outputs

| path | written by | contents |
| --- | --- | --- |
| `embeddings/plan.parquet` | `pool plan` | which slide goes to which shard (newest extraction per encoder and slide) |
| `embeddings/<encoder>/shard_<k>.h5` | one `pool run` | `slide_ids`, one `[n, dim]` float32 dataset per pooling, `failed_ids`, `failed_why` |
| `embeddings/<encoder>/progress/` | each `pool run` attempt | its own progress JSON, which `pool status` reads |
| `embeddings/lance/<encoder>.lance` | `pool export` | the encoder's pooled embeddings as one Lance dataset for downstream jobs: `slide_id`, `feature_path`, `n_patches`, and one float32 vector column per pooling (`mean`, `max`); rows sorted by slide id. Rerunning keeps datasets whose shards have not changed and replaces the rest. Probes read the shards, not this |
| `metadata/slides.parquet` | `slides` | one row per slide: patient, case, WSI path, organ label, predicted and reference stain, scanner, country, sex, age group |
| `results/probes/<run key>/` | `probe`, `sweep run` | `metrics.json` (status, spec, fingerprint, attrition, metrics, the pooled and per-fold confusion matrices as `{"labels", "counts"}`, the final model's search, config), and for done runs `folds.csv`, `predictions.csv` (with each slide's outer `fold`), `confusion_matrix.csv` (rows true, columns predicted), `model.npz` |
| `results/sweeps/<stamp>.csv` | `sweep plan` | the manifest: array task and run spec per row, never modified |
| `results/probes/summary.csv` | `collect` | one row per run |
| `results/report/index.html` | `report` | one self-contained page over every run dir: data, script, styles and fonts inlined |

Nothing is ever half-written at a final path. Shards and run dirs are written under a temporary name and published with an operation that refuses to overwrite. The first complete attempt wins, and a duplicate attempt discards its copy. Single-owner files (plan, progress, slide table, summary) are replaced atomically. The shards are the embedding store. There is no merge step, and `load_pooled` refuses an encoder until every shard is valid. A shard is valid when it matches the plan's slides and feature files for it and holds every pooling. So a changed feature index or a new pooling makes exactly the affected shards pending again.

`pool plan` never changes an existing plan silently, because a running pool array maps its array indices through it. If the feature index changed, it says so. Run `uv run pathomap pool plan --replace` once no pool array is running.

In Python:

```python
from pathomap import pool, probe, slides
from pathomap.registry import RunSpec

table = slides.load()                                   # + derived `organ` group
vmax = pool.load_pooled("virchow2", "max")              # raises PoolingIncomplete until every shard is valid
spec = RunSpec("logreg", "virchow2", "max", "all", "global", "he", "organ")   # validated on construction
selection = probe.select(table, vmax.coverage, spec)    # Selection, or Skipped with the reason

model = probe.load_model(probe.run_dir(spec))           # the final model; fold=0..4 for an outer-fold model
proba = model.predict_proba(vmax.X[vmax.coverage.rows(slide_ids)])   # [n, K], columns model.classes
```

`load_model` applies the run's standardization and method, so no caller re-implements either. A kNN model keeps no weights: it reads its training embeddings back from the pool store, so pass `pooled=vmax` when you already loaded it. On the device the run used, an outer-fold model reproduces that fold's rows of `predictions.csv` exactly.

## Downstream jobs: the Lance embeddings

`uv run pathomap pool export` writes one Lance dataset per encoder (a few minutes for all 7). Load it in any job with:

```python
from pathomap import embeddings
emb = embeddings.load("virchow2", "mean", with_slides=True, stage_dir=embeddings.node_local_dir())
emb.X          # [n, 2560] float32
emb.slides     # slide table rows aligned with X: organ, stain_pred, country, sex, age_group, scanner, champs_deid, ...
```

`stage_dir` copies the dataset once to node-local disk ($TMPDIR, else /tmp/$USER/pathomap) and reads it from there, so many jobs do not all read from the shared filesystem. Only the requested pooling column is read. `scripts/load_embeddings.py` is a template for a downstream job: `uv run --no-sync python scripts/load_embeddings.py --encoder virchow2 --pooling mean --organ liver --he-only [--out x.npz]`.

`pool.run_shard` and `slides.build` start worker processes with `spawn`, so a script that calls them needs an `if __name__ == "__main__":` guard. The `pathomap` command has one.
