# pathomap

Probes of pooled CHAMPS slide embeddings. pathomap pools the patch features of 7 encoders into one embedding per slide (mean and max), joins them to a table of per-slide facts (organ, stain, scanner, demographics), and runs the same nested, patient-grouped cross-validation for any combination of method (logistic regression, ridge, kNN), encoder, pooling, organ, country, stain filter and task (sex, age group, country, scanner, organ, stain). Single runs start from the terminal; the whole space runs as SLURM arrays.

pathomap ships no data. It needs access to a CHAMPS copy with the patch features and the files named at the top of [`src/pathomap/registry.py`](src/pathomap/registry.py).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a SLURM cluster with GPUs (fast fp64: A100, B200 or GH200).

```bash
git clone https://github.com/timhb/pathomap.git && cd pathomap
uv sync                                    # installs `pathomap`; rerun after dependency changes
ln -s <CHAMPS root> data/champs            # or: export PATHOMAP_CHAMPS=<CHAMPS root>
cp slurm/env.example.sh slurm/env.sh       # fill in your SLURM account and partitions
echo "source $PWD/slurm/env.sh" >> ~/.bashrc && source ~/.bashrc
```

Data, outputs and `slurm/env.sh` are git-ignored and stay on the cluster.

## Run it

From the repo root. Each `plan` and `status` command prints the `sbatch` line to submit.

```bash
# 1. Pool the patch features, and build the slide table at the same time
uv run pathomap pool plan                  # then submit the printed pool line
sbatch --partition="$PATHOMAP_CPU_PARTITION" slurm/slides.sbatch
uv run pathomap pool status --watch 60     # progress and ETA per shard
uv run pathomap pool export                # when pooled: one Lance dataset per encoder

# 2. One probe (on a GPU node; --device cpu for a small one)
uv run pathomap probe --encoder conch_v15 --pooling max --organ lung --task sex

# 3. Every run as a GPU array
uv run pathomap sweep plan                 # then submit the printed probe line; rerun later for what is missing

# 4. Results
uv run pathomap report --serve             # interactive results page on http://127.0.0.1:8765/
```

Rerunning anything is safe: finished shards and runs are skipped.

## Docs

- [docs/pipeline.md](docs/pipeline.md): every command with its output, interactive GPUs, resources and run times
- [docs/runs.md](docs/runs.md): the run space, the CV procedure and methods, and the policies behind each choice
- [docs/outputs.md](docs/outputs.md): every output file, using results and models from Python, loading the Lance embeddings
- [docs/report.md](docs/report.md): the results page
- [docs/testing.md](docs/testing.md): tests and the solver verification
