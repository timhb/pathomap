# pathomap

Probes of pooled CHAMPS slide embeddings. pathomap pools the patch features of 7 encoders into one embedding per slide (mean and max), joins them to one table of per-slide facts (organ, stain, scanner, demographics), and runs the same nested grouped CV on any combination of method, encoder, pooling, organ, scope, stain filter and task. The methods are L2 logistic regression (the default), ridge and kNN; ridge and kNN are fast screening probes. You pick one run from the terminal, or plan the whole space as SLURM arrays that you submit.

## Commands, in order

Run everything from the repo root. You submit every SLURM job yourself. Each `plan` and `status` command prints the exact `sbatch` line to use.

### Setup

pathomap reads the CHAMPS data; it ships none. You need access to a CHAMPS copy with the patch features and the files named at the top of `src/pathomap/registry.py`.

```bash
uv sync                                    # once, and after any dependency change: installs `pathomap`
ln -s <CHAMPS root> data/champs            # or export PATHOMAP_CHAMPS=<CHAMPS root>
cp slurm/env.example.sh slurm/env.sh       # fill in the SLURM account and partitions, then
echo "source $PWD/slurm/env.sh" >> ~/.bashrc
```

`data/`, `embeddings/`, `metadata/`, `results/`, `logs/` and `slurm/env.sh` are git-ignored: data and outputs stay on the cluster. The sbatch scripts name no account or partition: sbatch reads the account from `$SBATCH_ACCOUNT`, and the printed `sbatch` lines pass `--partition="$PATHOMAP_CPU_PARTITION"` or `"$PATHOMAP_GPU_PARTITION"`.

### Pipeline

```bash
# 1. Pooling: plan once, then submit the printed line
uv run pathomap pool plan
#   one row per encoder: slides, TB to read, shards, array range, shards pooled
#   submit from the repo root:  sbatch --partition="$PATHOMAP_CPU_PARTITION" --array=0-226%40 slurm/pool.sbatch
sbatch --partition="$PATHOMAP_CPU_PARTITION" --array=0-226%40 slurm/pool.sbatch

# 2. The slide table; independent of pooling, submit it at the same time
sbatch --partition="$PATHOMAP_CPU_PARTITION" slurm/slides.sbatch    # -> metadata/slides.parquet

# 3. Watch pooling: every shard, then one shard's log
uv run pathomap pool status --watch 60
tail -f logs/pool_<jobid>_<array index>.out
#   virchow2 shard 17 [array 162]: 312/861 slides (36%), 0 failed, 1.6 slides/s, 74 MB/s, ETA 5m41s
uv run pathomap pool status --failed     # slides whose features could not be read, with the error
uv run pathomap pool export              # once pooling is done: embeddings/lance/<encoder>.lance for downstream jobs

# 4. One probe, ad hoc, on a GPU node (or --device cpu for a small one)
uv run pathomap probe --encoder conch_v15 --pooling max --organ lung --task sex
#   method defaults to logreg, scope to global, stain filter to he
#   -> results/probes/logreg/conch_v15/max/lung/global/he/sex/{metrics.json,folds.csv,predictions.csv,confusion_matrix.csv,model.npz}
uv run pathomap probe --method ridge --encoder conch_v15 --pooling max --organ lung --task sex

# 5. The sweep: every runnable run that is not done yet, as one array (every axis flag takes several values)
uv run pathomap sweep plan                # every method; e.g. --method ridge knn --encoder conch_v15 musk --task sex age_group
#   11,508 runs in scope: 0 done, 0 stale, 11,508 pending, 0 waiting
#   wrote results/sweeps/<stamp>.csv: 11,508 runs in 560 array tasks
#   submit from the repo root:  sbatch --partition="$PATHOMAP_GPU_PARTITION" --array=0-559%24 slurm/probe.sbatch results/sweeps/<stamp>.csv
sbatch --partition="$PATHOMAP_GPU_PARTITION" --array=0-559%24 slurm/probe.sbatch results/sweeps/<stamp>.csv

# 6. Results and leftovers
uv run pathomap collect --manifest results/sweeps/<stamp>.csv   # -> results/probes/summary.csv
uv run pathomap sweep plan                # after failures or timeouts: plans only what is still missing
uv run pathomap report --serve            # browse every run in the browser, see "Browsing results"
```

`sweep plan` plans only encoders whose pooling is complete and only once the slide table exists. It says what it is waiting on, and writes no manifest while nothing is runnable. Plan again as encoders finish: the small encoders get the low array indices, so musk and conch_v15 are ready first.

Rerunning anything is safe. `pool run` on a pooled shard and `probe` on a done run skip the work. A resubmitted array only redoes what is missing.

## What a run is

A run is one `(method, encoder, pooling, organ, scope, stain, task)`. Its key is also its directory: `results/probes/<method>/<encoder>/<pooling>/<organ>/<scope>/<stain>/<task>/`. All choices are listed in `src/pathomap/registry.py`. Adding an encoder, pooling, organ group, country, stain filter or task means adding one entry there, and the CLI flags and the sweep pick it up. A method is a name in `registry.METHODS` plus its record in `src/pathomap/methods.py`.

| axis | choices |
| --- | --- |
| method | logreg (default), ridge, knn |
| encoder | virchow2, conch_v15, uni_v2, hoptimus0, hoptimus1, resnet50, musk |
| pooling | mean, max (over all patches of the slide) |
| organ | lung (left_lung + right_lung), liver, cns (cns_post + cns_trans), bone_marrow, all (any of these four) |
| scope | global, or one country: BD, ET, KE, ML, MZ, SL, ZA |
| stain | he (default), all |
| task | sex, age_group, country, scanner, organ, stain |

The full space is 11,508 runs (3,836 per method) in 560 units of (encoder, pooling, organ, scope). One unit is one array task, which loads the pooled matrix once and runs its up to 33 runs in turn: every method, logreg first, then ridge, then kNN. Methods share a unit because ridge and kNN cost little next to logreg (see Resources), so a separate unit per method would mostly add matrix loads.

## Decided policies

- **Same procedure for every method.** Outer `StratifiedGroupKFold(5, shuffle=True, random_state=0)` grouped by patient (`champs_deid`). An inner `StratifiedGroupKFold(5, shuffle=True, random_state=0)` on each outer training part picks the method's hyperparameter by mean balanced accuracy. Standardization is per fold, then the method refits at the best value. Metrics are balanced accuracy, AUROC (macro one-vs-rest when there are more than 2 classes), macro F1 and accuracy. Only the model differs:
  - `logreg`: C from `1e-4 ... 100` (7 values). The batched torch Newton-CG L2 logistic regression minimizes scikit-learn's objective and is unchanged from `scripts/linear_probe_lung.py`.
  - `ridge`: alpha from `0.1 ... 1e5` (7 values). scikit-learn's `RidgeClassifier` objective: targets +1/-1 (one column for a binary task), sum of squared errors + alpha ||W||^2, unpenalized intercept. All alphas come from one eigendecomposition per training set, in float64. Its probabilities are the sigmoid (binary) or softmax of the decision values. They rank slides for AUROC and are not calibrated.
  - `knn`: k from 5, 10, 20, 50, 100 (capped at the training set size). Cosine similarity on the standardized features. Each neighbour votes with weight 1 / (count of its class in that training set), so a majority class does not swamp balanced accuracy. The probabilities are the normalized votes. Similarity ties go to the lower training row.
- **Final model.** After the 5 outer folds, each run repeats the search over all selected slides (its inner folds are then the outer folds) and refits on all of them at the chosen value. `model.npz` keeps the 5 outer-fold models and this final model.
- **Patients.** Slides without `champs_deid` are never probed, because CV groups by patient and the demographics join on it.
- **Organ.** Organ groups come from `reports/derived/slide_labels.parquet`. Slides labelled `other` and unlabelled slides are in no group, so no organ-filtered run sees them.
- **Scope.** The country is the case's `site_iso_code` in the demographics. PK and NG have too few featurized cases to be a scope. NG slides still count in `global`.
- **Stain filter.** `he` keeps slides that the `stain_virchow2_v1` classifier, applied to CHAMPS' `virchow2_meanpool`, predicts as H&E. This is the same as the old lung probe. `all` keeps every slide, including the few that have no prediction.
- **Tasks.**
  - `sex`: Male vs Female.
  - `age_group`: the demographics' 6 age groups.
  - `country`: only in the global scope.
  - `scanner`: read from the WSI header. For `.ndpi` it is the Make and Model tags, such as `Hamamatsu C13140` or `Hamamatsu C13210`. For `.svs` it is `Aperio <ScanScope ID>`: AT2, SS7220 or HUC-SCANSCOPE. Slides whose header is unreadable, such as corrupt `.ndpi` files and `.svs` files with an empty description, are left out of this task only.
  - `organ`: classes lung, liver, cns and bone_marrow. Only with `--organ all`.
  - `stain`: the reference labels (`true_stain` in `stain_predictions_virchow2_v1.csv`). It ignores the stain filter (its key always says `all`) and the organ filter. **For the stain task, `organ=all` means every reference-labelled slide, whatever its organ label.** Every non-H&E reference slide lacks an organ label, so with the organ filter every stain run would have one class. `metrics.json` records this as `organ_filter`.
- **Minimum cases.** A class needs 25 distinct patients in a run (5 outer x 5 inner folds), or it is dropped. A run left with fewer than 2 classes is recorded as `skipped` with the reason. The run also records its attrition (slides left after each filter) and its dropped classes with their patient counts. Before fitting, every outer test, outer train and inner train part must hold every class, or the run is skipped too.
- **Done, stale, pending.** Each run stores a fingerprint of its inputs: the selected slides' ids, patients, labels and feature files. A run is *done* when its stored fingerprint equals the current one, *stale* when the slide table or pooling changed under it, and *pending* when it has no directory. `sweep plan` plans pending and stale runs, and a stale directory is replaced. Code changes are not fingerprinted. After changing a method's code, rerun with `pathomap probe ... --force`, or delete the affected run dirs and plan again.

## Outputs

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

### Interactive GPUs

`scripts/interactive_sweep.sh MANIFEST [--reverse]` runs a manifest on every GPU of an interactive allocation, one worker per GPU. Worker g of N takes array tasks g, g+N, ...; each worker is one `pathomap sweep run --index ...` process that loads the slide table once and reuses a pooled matrix across consecutive tasks of the same encoder and pooling. Done runs are skipped, so it can run next to a batch array. Logs: `logs/interactive_<manifest>_gpu<g>.log`. Run it inside tmux.

```bash
uv run pathomap sweep plan --method ridge      # e.g. a ridge-only manifest
srun --partition=<interactive GPU partition> --gres=gpu:a40:2 \        # account from $SLURM_ACCOUNT
     --cpus-per-task=8 --mem=64G --time=08:00:00 --pty bash
scripts/interactive_sweep.sh results/sweeps/<stamp>.csv
```

### Downstream jobs

`uv run pathomap pool export` writes one Lance dataset per encoder (a few minutes for all 7). Load it in any job with:

```python
from pathomap import embeddings
emb = embeddings.load("virchow2", "mean", with_slides=True, stage_dir=embeddings.node_local_dir())
emb.X          # [n, 2560] float32
emb.slides     # slide table rows aligned with X: organ, stain_pred, country, sex, age_group, scanner, champs_deid, ...
```

`stage_dir` copies the dataset once to node-local disk ($TMPDIR, else /tmp/$USER/pathomap) and reads it from there, so many jobs do not all read from the shared filesystem. Only the requested pooling column is read. `scripts/load_embeddings.py` is a template for a downstream job: `uv run --no-sync python scripts/load_embeddings.py --encoder virchow2 --pooling mean --organ liver --he-only [--out x.npz]`.

`pool.run_shard` and `slides.build` start worker processes with `spawn`, so a script that calls them needs an `if __name__ == "__main__":` guard. The `pathomap` command has one.

## Browsing results

```bash
uv run pathomap report                    # -> results/report/index.html (one self-contained file; about 1 min for ~4k runs)
uv run pathomap report --serve            # the same, then serves results/report/ on http://127.0.0.1:8765/ until Ctrl-C
uv run pathomap report --serve --port 9000
```

Over VS Code Remote, `--serve` is the way to view it: VS Code forwards the port to your machine (Ports panel), so the printed URL opens in your own browser. The page is one file with no network access, so you can also download it and open it from disk. It reads the run dirs when you run the command, so run it again after a sweep.

The page shows:

- filters for every axis, the status, a minimum case count, and the metric (AUROC, balanced accuracy, macro F1, accuracy), with an option to show AUROC and balanced accuracy as lift over chance (0.5 and 1/K, K per run). Every view follows the filters, and the URL keeps the whole view, so a bookmark reopens it;
- the top runs by the metric, mean with a ±1 std whisker;
- two heatmaps of the best or mean metric per cell, encoder × task and scope × task by default (any two axes);
- paired comparisons as scatter plots against the diagonal: mean vs max pooling, he vs all stain, and method vs method (any axis and two of its values), with how often B wins and the median difference;
- a sortable, searchable table of every run, skipped runs with their reason;
- for any run (click it): its spec and run dir, metrics with chance level, per-fold metrics and chosen hyperparameter, the pooled confusion matrix (row % or counts), class counts, dropped classes and attrition.

Charts use done runs only. The paired comparisons ignore the filter on the compared axis.

## Comparison with the old lung probe

`results/linear_probes/conch_v15_lung/` (from the old scripts, kept as reference) corresponds to `logreg/conch_v15/mean/lung/global/he/{sex,age_group,country}`. The new runs will be close to its `summary.csv` but not identical. Three things differ:

- rows are ordered by slide id, not left_lung then right_lung, and the shuffled `StratifiedGroupKFold` assigns folds by row position;
- the mean pool is accumulated in float64, not float32;
- NG drops out of the country task by the 25-case rule rather than by name.

On the same rows and embeddings, `probe.cross_validate` with method logreg returns exactly the old `probe()`'s folds and probabilities. `tests/test_method_unchanged.py` checks this against the old script, kept verbatim as `tests/fixtures/linear_probe_lung.py`.

## Resources and time (estimates)

Measured numbers come from a shared node with a 4-CPU limit and a load average of about 34 from other jobs. Everything labelled *estimate* extrapolates from them. `pool status` and each run's `elapsed_s` give the real numbers within minutes of submitting.

| step | measured | estimate for the full job |
| --- | --- | --- |
| `pool plan` | 16 s; shards of about 50 GB; largest slide under 1 GB | |
| pooling, per array task | virchow2: 36 MB/s with 1 reader, 130 MB/s with 4 (3.6x, so per-process bound at this scale). conch_v15: 19 slides/s with 4 readers (small files, per-file cost dominates). Both include about 5 s of worker start-up. | With 8 readers: about 250 MB/s, so a 50 GB virchow2 shard takes about 3-4 min and a conch_v15 shard (11.6k small slides) about 5 min. At the 1-reader rate a shard still finishes in about 25 min, far under the 6 h limit. Memory: at most 8 x 0.72 GB slides in flight, well under 32 GB. |
| pooling, all 227 shards at `%40` | | Bounded by the shared filesystem, not by the tasks. 40 tasks at 250 MB/s would need 10 GB/s and finish in about 30 min. At 2 GB/s aggregate it takes about 1.6 h. Raise or lower `%40` once `pool status` shows the aggregate MB/s. |
| `slides.sbatch` | stain prediction: about 70k slides in 13 s. Scanner headers: 30/s with 4 processes. | About 70k headers with 32 processes: about 4-5 min if it scales linearly; the whole job about 10 min against a 2 h limit. |
| `sweep plan` | 71 ms per run to fingerprint, on a synthetic 70k-slide table; 27 s when nothing is runnable (mostly importing torch) | The full space: about 5 min. The 3 methods of a run share one selection, so it is fingerprinted once. |
| one probe run | The old conch_v15 lung probes (about 18k slides x 768 features) took 2.5-5.5 min per task with logreg on an RTX 2080 Ti. The same data on 4 CPUs, including the final model: ridge 26-29 s per task, kNN 70-72 s, logreg about 5 min per fold, so about 30 min per task. On CPU, 140 slides take a few seconds. | The largest units (organ `all`, global: about 45k slides; virchow2 has 2,560 features) do about 8x that logreg work. On an A100, whose fp64 rate is far above a 2080 Ti's, expect minutes per logreg run and seconds per ridge or kNN run. Not measured here (no GPU). A unit runs up to 11 logreg runs, so even at 45 min per run it stays under the 12 h limit, and its 22 ridge and kNN runs add little. The fp64 batch for that unit is about 4 GB of GPU memory. Every run also fits a final model, one more search and refit on top of the 5 folds, so about 20% more work than the old probe. |

## Checking it

```bash
uv run pytest tests -q          # needs the CHAMPS data; pools ~230 real slides into a tmp dir; includes logreg vs tests/fixtures/linear_probe_lung.py
uv run pytest verification/test_fit_optimality.py -q     # the solver, see .claude/skills/verify-logreg-fit
uv run python verification/fit_mutants.py               # the solver check still catches 5 planted bugs
uv run python verification/coverage_hash.py             # 357b07bf975d2c7a while the solver is unchanged
```

The tests send every output to a tmp dir. They read the real CHAMPS sources and never write under `embeddings/`, `metadata/` or `results/`. The four pre-package scripts are gone from the repo. `results/linear_probes/` and `embeddings/conch_v15_meanpool*` are their outputs and stay as reference.
