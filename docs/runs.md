# What a run is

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

The full space is 11,508 runs (3,836 per method) in 560 units of (encoder, pooling, organ, scope). One unit is one array task, which loads the pooled matrix once and runs its up to 33 runs in turn: every method, logreg first, then ridge, then kNN. Methods share a unit because ridge and kNN cost little next to logreg (see [pipeline.md](pipeline.md#resources-and-time-estimates)), so a separate unit per method would mostly add matrix loads.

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

## Comparison with the old lung probe

`results/linear_probes/conch_v15_lung/` (from the old scripts, kept as reference) corresponds to `logreg/conch_v15/mean/lung/global/he/{sex,age_group,country}`. The new runs will be close to its `summary.csv` but not identical. Three things differ:

- rows are ordered by slide id, not left_lung then right_lung, and the shuffled `StratifiedGroupKFold` assigns folds by row position;
- the mean pool is accumulated in float64, not float32;
- NG drops out of the country task by the 25-case rule rather than by name.

On the same rows and embeddings, `probe.cross_validate` with method logreg returns exactly the old `probe()`'s folds and probabilities. `tests/test_method_unchanged.py` checks this against the old script, kept verbatim as `tests/fixtures/linear_probe_lung.py`.
