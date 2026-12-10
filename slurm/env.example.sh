# Cluster settings pathomap needs. Copy to slurm/env.sh (git-ignored), fill in, and source it from
# ~/.bashrc:  source <repo>/slurm/env.sh
export SBATCH_ACCOUNT=<slurm account>             # read by sbatch
export SLURM_ACCOUNT="$SBATCH_ACCOUNT"            # read by srun (interactive allocations)
export PATHOMAP_CPU_PARTITION=<cpu batch partition>          # pool.sbatch, slides.sbatch
export PATHOMAP_GPU_PARTITION=<gpu batch partition>          # probe.sbatch: needs fast fp64 (A100/B200/GH200)
# export PATHOMAP_CHAMPS=<CHAMPS root>            # optional; default: data/champs in the repo (a symlink)
