# Browsing results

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
