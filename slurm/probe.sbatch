#!/bin/bash
# One array task = one unit (encoder, pooling, organ, scope) of a sweep manifest: loads the pooled
# matrix once, then runs that unit's specs (up to 33: methods x tasks x stain filters) in order on one GPU.
# Submit from the repo root with the line `uv run pathomap sweep plan` prints, e.g.
#   sbatch --partition="$PATHOMAP_GPU_PARTITION" --array=0-559%24 slurm/probe.sbatch results/sweeps/<stamp>.csv
# Runs already done are skipped, so a timed-out or failed task is fixed by planning and submitting again.
# logreg's fit and ridge's solve run in float64: use A100/B200/GH200, not rtx_pro_6000 (1/64-rate fp64).
#SBATCH --job-name=pathomap-probe
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/probe_%A_%a.out
set -euo pipefail
exec uv run --no-sync pathomap sweep run "$1" --index "$SLURM_ARRAY_TASK_ID" --device cuda
