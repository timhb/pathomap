# Running the pipeline on SLURM

Run everything from the repo root. You submit every SLURM job yourself; each `plan` and `status` command prints the exact `sbatch` line to use. Set up the repo first (see the README).

The sbatch scripts name no account or partition: sbatch reads the account from `$SBATCH_ACCOUNT`, and the printed lines pass `--partition="$PATHOMAP_CPU_PARTITION"` or `"$PATHOMAP_GPU_PARTITION"` (set in `slurm/env.sh`, see `slurm/env.example.sh`).

## Commands, with their output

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
uv run pathomap report --serve            # browse every run in the browser, see report.md
```

`sweep plan` plans only encoders whose pooling is complete and only once the slide table exists. It says what it is waiting on, and writes no manifest while nothing is runnable. Plan again as encoders finish: the small encoders get the low array indices, so musk and conch_v15 are ready first.

Rerunning anything is safe. `pool run` on a pooled shard and `probe` on a done run skip the work. A resubmitted array only redoes what is missing.

## Interactive GPUs

`scripts/interactive_sweep.sh MANIFEST [--reverse]` runs a manifest on every GPU of an interactive allocation, one worker per GPU. Worker g of N takes array tasks g, g+N, ...; each worker is one `pathomap sweep run --index ...` process that loads the slide table once and reuses a pooled matrix across consecutive tasks of the same encoder and pooling. Done runs are skipped, so it can run next to a batch array. Logs: `logs/interactive_<manifest>_gpu<g>.log`. Run it inside tmux.

```bash
uv run pathomap sweep plan --method ridge      # e.g. a ridge-only manifest
srun --partition=<interactive GPU partition> --gres=gpu:a40:2 \        # account from $SLURM_ACCOUNT
     --cpus-per-task=8 --mem=64G --time=08:00:00 --pty bash
scripts/interactive_sweep.sh results/sweeps/<stamp>.csv
```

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
