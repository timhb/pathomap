# Checking it

```bash
uv run pytest tests -q          # needs the CHAMPS data; pools ~230 real slides into a tmp dir; includes logreg vs tests/fixtures/linear_probe_lung.py
uv run pytest verification/test_fit_optimality.py -q     # the solver, see .claude/skills/verify-logreg-fit
uv run python verification/fit_mutants.py               # the solver check still catches 5 planted bugs
uv run python verification/coverage_hash.py             # 357b07bf975d2c7a while the solver is unchanged
```

The tests send every output to a tmp dir. They read the real CHAMPS sources and never write under `embeddings/`, `metadata/` or `results/`. The four pre-package scripts are gone from the repo. `results/linear_probes/` and `embeddings/conch_v15_meanpool*` are their outputs and stay as reference.
