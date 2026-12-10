#!/bin/bash
# Build metadata/slides.parquet (organ, stain, demographics, scanner per slide). One job; reading
# ~70k WSI headers for the scanner dominates, so it uses a 32-process pool.
# Independent of pooling: submit it alongside the pool array.
#   sbatch --partition="$PATHOMAP_CPU_PARTITION" slurm/slides.sbatch
#SBATCH --job-name=pathomap-slides
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slides_%j.out
set -euo pipefail
exec uv run --no-sync pathomap slides --workers "$SLURM_CPUS_PER_TASK"
