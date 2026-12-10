#!/bin/bash
# One shard of the pooling plan per array task: reads ~50 GB of patch features once, writes
# embeddings/<encoder>/shard_<k>.h5 (every pooling at once) and logs progress every 30 s.
# Submit from the repo root with the line `uv run pathomap pool plan` prints, e.g.
#   sbatch --partition="$PATHOMAP_CPU_PARTITION" --array=0-226%40 slurm/pool.sbatch
# Idempotent: a task whose shard is already valid exits at once, so resubmitting a range is safe.
#SBATCH --job-name=pathomap-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/pool_%A_%a.out
set -euo pipefail
# --no-sync: hundreds of concurrent tasks must not race to rebuild .venv; run `uv sync` once on the login node.
exec uv run --no-sync pathomap pool run --index "$SLURM_ARRAY_TASK_ID" --workers "$SLURM_CPUS_PER_TASK"
