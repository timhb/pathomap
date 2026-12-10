"""pathomap: probes (logistic regression, ridge, kNN) of pooled CHAMPS slide embeddings.

Module map (each module owns the files named; no other module writes them):
    registry  run space (methods, encoders, poolings, organs, scopes, stain filters, tasks), RunSpec, paths
    logreg    the verified solver: fit, predict_proba, standardize, C_GRID, TOL, MAX_* (leaf module)
    methods   the probe methods (logreg, ridge, knn): grid, batched search fit, refit, saved arrays
    files     publish-once and replace-atomically helpers every writer uses
    pool      embeddings/: plan, shards, progress, lance export; load_pooled, export
    embeddings  read side of the lance export for downstream jobs: load, stage (no torch)
    slides    metadata/slides.parquet: build, load
    probe     results/probes/<run key>/: select, cross_validate, run, load_model
    sweep     results/sweeps/*.csv, results/probes/summary.csv: plan, run_array_task, collect
    cli       `pathomap ...` argument parsing only
"""
