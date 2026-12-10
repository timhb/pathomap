---
name: verify-logreg-fit
description: Check that the batched torch Newton-CG logistic regression `fit` in src/pathomap/logreg.py still returns, for every model in a batch, the minimizer of scikit-learn's L2 LogisticRegression objective on that model's own training set. Use for any change to fit, predict_proba, standardize, TOL, C_GRID, MAX_NEWTON, MAX_CG or MAX_LINE_SEARCH in that module, when moving the solver, or when a probe's metrics look off and you suspect the solver.
---

# Verify the batched logistic-regression fit

## The property

Every model that `fit` returns is the minimizer of scikit-learn's L2 logistic-regression objective, `mean log-loss + ||W||^2 / (2 C n)` with an unpenalized intercept, on its own training set, whatever else shares the batch.

**Harm if it breaks:** every linear-probe number in `results/linear_probes/` (balanced accuracy, AUROC, macro-F1, the chosen C) is computed from models that are not the sklearn logistic regression the docs and `metrics.json` claim. The run still finishes and prints believable metrics, so nothing else flags it. The likeliest way to break it is the padding in `fit`: inner CV folds have different sizes, so `fit` pads them to one tensor, and any place that uses the padded length or counts padding rows changes the objective for the smaller folds only.

## How it is checked

Tool: property-based testing with [Hypothesis](https://hypothesis.readthedocs.io), run on the real `fit` (not a model of it). Python and torch have no verifier that can prove numerical code correct, so the check tries many generated batches instead of proving all of them. It was chosen over a hand-written model because the risk is in the tensor code itself (padding, masks, broadcasting), which only running that code exercises.

[verification/test_fit_optimality.py](../../../verification/test_fit_optimality.py) generates batches of 1–3 standardized training sets of different sizes (so padding always runs), 2–4 classes (the binary single-logit path and the softmax path), 1–3 values from `C_GRID`, and features with mixed scales and signal. For every model in the batch it checks:

1. **Optimality certificate.** An independent float64 numpy gradient of the objective, computed on that model's unpadded rows at the returned `(W, b)`, has max |entry| ≤ `2 * TOL` (the factor 2 allows for the cast to float32 on return). The objective is convex, so a near-zero gradient means a near-optimal model.
2. **The convergence report is truthful.** `fit` reports max |grad| ≤ `TOL`, and no model's true gradient is above what `fit` reported.
3. **sklearn oracle.** `fit` is run again with the stop tightened to `1e-6`, and `predict_proba` must match `sklearn.linear_model.LogisticRegression(C=C, tol=1e-10)` within `1e-4`. This guards against the test's own reference gradient sharing a misconception with `fit` about what sklearn minimizes. At the real `TOL = 1e-4` the two can differ by about 3e-3 in probability when C = 100, because weak regularization makes the optimum flat. That is the stopping tolerance, not a bug.

## When to run it

Run it when a change touches anything in **Coverage** below. A change only to `src/pathomap/probe.py` (`select`, `cross_validate`, `evaluate`, the run dir, `load_model`), `methods.py` (the ridge and kNN methods, and the logreg record that calls `fit`), `registry.py`, `pool.py`, `slides.py`, `sweep.py` or `cli.py` does not need it.

`src/pathomap/logreg.py` holds only the covered names and imports nothing from the rest of the package: the test loads it by path, and every mutant's text must match it exactly once. Keep other code out of it.

## Run it

From the repo root:

```bash
uv run pytest verification/test_fit_optimality.py -q                      # 60 fixed examples, ~1 min (most of it is importing torch from /sc)
HYPOTHESIS_PROFILE=deep uv run pytest verification/test_fit_optimality.py -q   # 1000 random examples, ~3 min
PATHOMAP_FIT_DEVICE=cuda uv run pytest verification/test_fit_optimality.py -q  # on a GPU node, the device the real probe uses
```

The default profile is derandomized, so it gives the same result on every run. Use `deep` before you hand off a change to `fit`.

## Read a failure

The failure message names the model: `training set 0 (n=21) of 3, C=0.1, 3 classes: true max|grad| 1.34e-01 > 2e-04`. Hypothesis then prints the smallest batch it found that still fails.

- **`true max|grad| ... > 2e-04` for a smaller training set in a multi-set batch, while sets of the largest size pass:** padding leaks into the objective. Look for `mask.shape[1]`, `len(X)` on padded tensors, or padding rows that are not zeroed by `weight`. This is a real bug.
- **`true max|grad|` fails even with one training set:** `fit` minimizes a different objective, for example a penalized intercept or a wrong penalty scale. This is a real bug unless sklearn's objective is no longer the goal. In that case change the docstring, `true_gradient` and this skill together.
- **`fit reported X but true max|grad| is Y`:** the convergence report hides a model that did not converge, so the "did not converge" warning that the logreg record in `methods.py` prints would stay silent. This is a real bug.
- **`fit did not converge: reported max|grad| ...`** (often with C = 1e-4 or 100): either `fit` cannot reach `TOL` within `MAX_NEWTON` steps on that batch, or the step logic is broken. Copy `src/pathomap/logreg.py` to the scratchpad, raise `MAX_NEWTON` in the copy, and rerun with `PATHOMAP_FIT_SOURCE=<copy>`. If it then converges, the iteration cap is too low for that case. That is a real limitation to report, so do not raise the bound in the test to hide it. If it still does not converge, the solver is broken.
- **`differs from sklearn` only, with checks 1 and 2 passing:** `fit` and `true_gradient` agree with each other but not with sklearn. Check sklearn's objective (version in `uv.lock`) before you touch `fit`. This is a modeling error in the test if sklearn changed, and a real bug otherwise.
- **`AttributeError: module 'logreg' has no attribute ...`:** a covered name was renamed. Update the test, `coverage_hash.py` and this skill. This is not a finding about `fit`.

Never fix a failure by loosening `GRAD_BOUND`, `PROBA_ATOL` or `ORACLE_TOL`, or by shrinking the generated inputs. Report it with the failing example in the terms above. Do not change `fit` unless the user asks you to.

## Show the check still bites

After any edit to the test, run the mutant suite. Each mutant is one plausible bug, applied to a temporary copy of `src/pathomap/logreg.py` (the real file is not touched). Every one must be `caught`:

```bash
uv run python verification/fit_mutants.py   # ~5 min, exit 0 = all caught
```

The mutants are: the loss mean divides by the padded length, the penalty uses the padded length, padding rows count as training rows, the intercept is penalized (consistently in loss, gradient and Hessian), and the loop stops when the first model converges and reports only that model. If a mutant prints `STALE`, the code it edits has changed. Update its text in `MUTANTS` to the new code so that it expresses the same bug.

## When you change `fit` on purpose

1. Run the default check, then the `deep` check. If the intended objective changed, update `true_gradient`, the docstrings and the **property** above first.
2. Run `fit_mutants.py` and update any `STALE` mutant.
3. Confirm by reading the code that the test still describes it. For example, check that the generated batches still cover every code path (a new `n_classes` branch, a new dtype, a new argument).
4. Update the fingerprint in **Coverage**, and do that only after steps 1–3.

## Coverage

- **Verified:** `fit`, `predict_proba`, `standardize` and the constants `TOL`, `C_GRID`, `MAX_NEWTON`, `MAX_CG`, `MAX_LINE_SEARCH` in [src/pathomap/logreg.py](../../../src/pathomap/logreg.py).
- **Fingerprint last confirmed:** `357b07bf975d2c7a` on 2026-12-09, on CPU. The repo has no git, so this is a hash of the covered code (comments and formatting excluded). To compare it with the current code, run `uv run python verification/coverage_hash.py`. A different value means the covered code changed after the check was last confirmed to describe it, so rerun the check and work through **When you change `fit` on purpose** before you update the fingerprint.
- **Bounds:** 1–3 training sets of 6–40 rows, 1–6 features, 2–4 classes with every class present in each set, 1–3 values of C from `C_GRID`. Passing is evidence for these cases, not a proof for all inputs.
- **Not covered:**
  - The scale of the real probe (up to ~50k rows, up to 2,560 features, 5 inner folds × 7 C values per batch). Convergence there is reported per fold as `inner_max_grad` and `refit_max_grad` in each `metrics.json`. A value above `1e-4` there means that fold's models are not optimal.
  - A training set that lacks a class. The intercept for that class then has no finite optimum, and `fit` does not converge. `probe.cross_validate` checks every split before fitting and records the run as skipped instead, but that guard is not part of this check.
  - GPU numerics, unless you run with `PATHOMAP_FIT_DEVICE=cuda`. The fingerprint above was confirmed on CPU only.
  - Everything in `src/pathomap/probe.py` and `methods.py`: slide selection, cross-validation splits, grouping by `champs_deid` (patient leakage), choice of C, and metrics.
