"""Linear probes for sex, age group and country on pooled left+right lung slide embeddings.

One sample per H&E slide; left and right lung share one classifier. Outer 5-fold
StratifiedGroupKFold by champs_deid; per-fold standardization + L2 logistic regression
with C tuned by an inner 5-fold grouped CV on balanced accuracy.

The logistic regression runs in torch (GPU by default) and minimizes scikit-learn's
LogisticRegression objective: mean log-loss + ||W||^2 / (2 C n), unpenalized intercept,
a single logit for binary tasks and a full softmax otherwise, stopping when the max
absolute gradient drops below 1e-4 (sklearn's tol). All inner (fold, C) fits of one
outer fold are solved as one batch by Newton-CG with per-model CG, step size and stopping.

Writes <out_dir>/summary.csv, and per task: folds.csv, predictions.csv,
confusion_matrix.csv, metrics.json.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn.utils.rnn import pad_sequence

DEMOGRAPHICS = Path(  # relative to the CHAMPS root; the original held the absolute cluster path
    "level-2-deidentified-data/CHAMPS_de_identified_data/"
    "CHAMPS_deid_basic_demographics.csv"
)
ORGANS = ["left_lung", "right_lung"]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
TOL = 1e-4
MAX_NEWTON = 100
MAX_CG = 500
MAX_LINE_SEARCH = 30
TASKS = {
    "sex": ("sex", ["Male", "Female"]),
    "age_group": ("age_group", None),
    "country": ("site_iso_code", None),
}
EXCLUDE = {"country": ["NG"]}


def load(organ_dir):
    frames, embeddings = [], []
    for organ in ORGANS:
        slides = pd.read_csv(organ_dir / f"{organ}.csv", dtype=str)
        with h5py.File(organ_dir / f"{organ}.h5") as f:
            assert f["slide_ids"].asstr()[:].tolist() == slides.slide_id.tolist()
            embeddings.append(f["embeddings"][:])
        frames.append(slides.assign(organ=organ))
    return pd.concat(frames, ignore_index=True), np.concatenate(embeddings)


def standardize(train, *others):
    mean, std = train.mean(0), train.std(0, unbiased=False)
    std[std == 0] = 1
    return [(x - mean) / std for x in (train, *others)]


def fit(Xs, ys, Cs, n_classes):
    """Fit one logistic regression per (training set, C) with batched Newton-CG.

    Every model has its own CG solve, Armijo step and stopping test, so the batch only shares
    kernel launches. Losses and gradients are float64; Hessian-vector products are float32.
    Returns W [F, G, d, K], b [F, G, K] (float32) and the largest final max |grad| over models.
    """
    device = Xs[0].device
    K = 1 if n_classes == 2 else n_classes
    X64 = pad_sequence(Xs, batch_first=True).double()
    X32 = X64.float()
    mask = pad_sequence([torch.ones(len(x), device=device, dtype=torch.float64) for x in Xs], batch_first=True)
    weight = (mask / mask.sum(1, keepdim=True))[:, None, :, None]
    y = pad_sequence(ys, batch_first=True)
    Y = (y[..., None].double() if K == 1 else nnf.one_hot(y, K).double())[:, None]
    lam = 1 / (torch.tensor(Cs, device=device, dtype=torch.float64)[None, :, None, None] * mask.sum(1)[:, None, None, None])
    F, G, d = len(Xs), len(Cs), X64.shape[2]

    def logits(X, W, b):
        return torch.einsum("fnd,fgdk->fgnk", X, W) + b[:, :, None]

    def loss(W, b):
        z = logits(X64, W, b)
        nll = nnf.binary_cross_entropy_with_logits(z, Y.expand_as(z), reduction="none") if K == 1 else -(Y * z.log_softmax(-1)).sum(-1, keepdim=True)
        return (nll * weight).sum((2, 3)) + 0.5 * lam[..., 0, 0] * W.square().sum((2, 3))

    def gradient(W, b):
        z = logits(X64, W, b)
        p = torch.sigmoid(z) if K == 1 else z.softmax(-1)
        e = (p - Y) * weight
        return p, torch.einsum("fnd,fgnk->fgdk", X64, e) + lam * W, e.sum(2)

    def hvp(p, VW, Vb):
        z = logits(X32, VW.float(), Vb.float())
        r = (p * (1 - p) * z if K == 1 else p * (z - (p * z).sum(-1, keepdim=True))) * weight.float()
        return torch.einsum("fnd,fgnk->fgdk", X32, r).double() + lam * VW, r.sum(2).double()

    def dot(aW, ab, cW, cb):
        return (aW * cW).sum((2, 3)) + (ab * cb).sum(2)

    def divide(num, den, where):
        return torch.where(where, num / torch.where(where, den, 1), 0)

    W = torch.zeros(F, G, d, K, device=device, dtype=torch.float64)
    b = torch.zeros(F, G, K, device=device, dtype=torch.float64)
    for _ in range(MAX_NEWTON):
        p, gW, gb = gradient(W, b)
        max_grad = torch.maximum(gW.abs().amax((2, 3)), gb.abs().amax(2))
        active = max_grad > TOL
        if not active.any():
            break
        p = p.float()
        g_norm = dot(gW, gb, gW, gb).sqrt()
        cg_tol = torch.clamp(g_norm.sqrt(), max=0.5) * g_norm
        sW, sb = torch.zeros_like(W), torch.zeros_like(b)
        rW, rb = -gW, -gb
        dW, db = rW.clone(), rb.clone()
        rs = dot(rW, rb, rW, rb)
        solving = active.clone()
        for _ in range(MAX_CG):
            HW, Hb = hvp(p, dW, db)
            alpha = divide(rs, dot(dW, db, HW, Hb), solving)
            sW, sb = sW + alpha[..., None, None] * dW, sb + alpha[..., None] * db
            rW, rb = rW - alpha[..., None, None] * HW, rb - alpha[..., None] * Hb
            rs_new = dot(rW, rb, rW, rb)
            solving &= rs_new.sqrt() > cg_tol
            if not solving.any():
                break
            beta = divide(rs_new, rs, solving)
            dW, db = rW + beta[..., None, None] * dW, rb + beta[..., None] * db
            rs = torch.where(solving, rs_new, rs)

        f0, slope = loss(W, b), dot(gW, gb, sW, sb)
        step = torch.ones(F, G, device=device, dtype=torch.float64)
        searching = active.clone()
        for _ in range(MAX_LINE_SEARCH):
            searching &= loss(W + step[..., None, None] * sW, b + step[..., None] * sb) > f0 + 1e-4 * step * slope
            if not searching.any():
                break
            step = torch.where(searching, step / 2, step)
        step = torch.where(active, step, 0)
        W, b = W + step[..., None, None] * sW, b + step[..., None] * sb

    _, gW, gb = gradient(W, b)
    max_grad = max(gW.abs().max().item(), gb.abs().max().item())
    return W.float(), b.float(), max_grad


def predict_proba(W, b, X):
    logits = X @ W + b
    if W.shape[-1] == 1:
        p = torch.sigmoid(logits[:, 0])
        return torch.stack([1 - p, p], 1)
    return torch.softmax(logits, 1)


def evaluate(y, proba, classes):
    pred = classes[proba.argmax(1)]
    auroc = (
        roc_auc_score(y == classes[1], proba[:, 1])
        if len(classes) == 2
        else roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)
    )
    return {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "auroc": auroc,
        "macro_f1": f1_score(y, pred, average="macro"),
    }


def probe(X, y, groups, seed, device):
    classes, y_idx = np.unique(y, return_inverse=True)
    X_all = torch.as_tensor(X, device=device, dtype=torch.float32)
    y_all = torch.as_tensor(y_idx, device=device)
    proba = np.zeros((len(y), len(classes)))
    folds = []
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(outer.split(X, y, groups)):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        splits = [(train[a], train[v]) for a, v in inner.split(X[train], y[train], groups[train])]
        scaled = [standardize(X_all[a], X_all[v]) for a, v in splits]
        W, b, inner_grad = fit([a for a, _ in scaled], [y_all[a] for a, _ in splits], C_GRID, len(classes))
        scores = np.array([
            [balanced_accuracy_score(y_idx[v], predict_proba(W[f, g], b[f, g], xv).argmax(1).cpu()) for g in range(len(C_GRID))]
            for f, ((_, xv), (_, v)) in enumerate(zip(scaled, splits))
        ]).mean(0)
        best_C = C_GRID[scores.argmax()]

        x_train, x_test = standardize(X_all[train], X_all[test])
        W, b, refit_grad = fit([x_train], [y_all[train]], [best_C], len(classes))
        proba[test] = predict_proba(W[0, 0], b[0, 0], x_test).cpu().numpy()
        folds.append({
            "fold": fold,
            "n_train": len(train),
            "n_test": len(test),
            "best_C": best_C,
            **evaluate(y[test], proba[test], classes),
            **{f"inner_bacc_C={c:g}": s for c, s in zip(C_GRID, scores)},
            "inner_max_grad": inner_grad,
            "refit_max_grad": refit_grad,
        })
        if max(inner_grad, refit_grad) > TOL:
            print(f"warning: fold {fold} did not converge (max |grad| {max(inner_grad, refit_grad):.2e})", flush=True)
        print({k: folds[-1][k] for k in ["fold", "best_C", "balanced_accuracy", "auroc", "macro_f1"]}, flush=True)
    return classes, proba, pd.DataFrame(folds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ-dir", type=Path, default=Path("embeddings/conch_v15_meanpool_by_organ"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/linear_probes/conch_v15_lung"))
    parser.add_argument("--demographics", type=Path, default=DEMOGRAPHICS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    slides, embeddings = load(args.organ_dir)
    demographics = pd.read_csv(args.demographics, dtype=str)
    slides["row"] = np.arange(len(slides))
    slides = slides[(slides.stain == "he") & slides.champs_deid.notna()]
    slides = slides.merge(demographics, on="champs_deid", how="inner", validate="many_to_one")

    summary = []
    for task, (column, keep) in TASKS.items():
        data = slides[slides[column].notna() & ~slides[column].isin(EXCLUDE.get(task, []))]
        if keep:
            data = data[data[column].isin(keep)]
        data = data.reset_index(drop=True)
        y = data[column].to_numpy()
        print(f"{task}: {len(data)} slides, {data.champs_deid.nunique()} cases", flush=True)

        classes, proba, folds = probe(embeddings[data.row], y, data.champs_deid.to_numpy(), args.seed, args.device)

        out = args.out_dir / task
        out.mkdir(parents=True, exist_ok=True)
        folds.to_csv(out / "folds.csv", index=False)
        predictions = data[["slide_id", "champs_deid", "organ", column]].assign(
            predicted=classes[proba.argmax(1)], **{f"p_{c}": proba[:, i] for i, c in enumerate(classes)}
        )
        predictions.to_csv(out / "predictions.csv", index=False)
        pd.DataFrame(
            confusion_matrix(y, classes[proba.argmax(1)], labels=classes), index=classes, columns=classes
        ).rename_axis("true \\ predicted").to_csv(out / "confusion_matrix.csv")

        metrics = ["balanced_accuracy", "auroc", "macro_f1"]
        result = {
            "task": task,
            "label_column": column,
            "classes": classes.tolist(),
            "class_counts": data[column].value_counts().to_dict(),
            "n_slides": len(data),
            "n_cases": int(data.champs_deid.nunique()),
            "slides_by_organ": data.organ.value_counts().to_dict(),
            **{f"{m}_mean": folds[m].mean() for m in metrics},
            **{f"{m}_std": folds[m].std() for m in metrics},
        }
        (out / "metrics.json").write_text(json.dumps({
            **result,
            "folds": folds.to_dict("records"),
            "config": {
                "organ_dir": str(args.organ_dir.resolve()),
                "demographics": str(args.demographics),
                "organs": ORGANS,
                "stain": "he",
                "excluded": EXCLUDE.get(task, []),
                "outer_cv": "StratifiedGroupKFold(5, shuffle) by champs_deid",
                "inner_cv": "StratifiedGroupKFold(5, shuffle) by champs_deid",
                "model": "per-fold standardization + L2 logistic regression (torch batched Newton-CG, sklearn objective)",
                "C_grid": C_GRID,
                "tol": TOL,
                "max_newton": MAX_NEWTON,
                "max_cg": MAX_CG,
                "selection_metric": "balanced_accuracy",
                "seed": args.seed,
                "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else args.device,
            },
        }, indent=2, default=float))
        summary.append(result)

    pd.DataFrame(summary).drop(columns=["classes", "class_counts", "slides_by_organ"]).to_csv(
        args.out_dir / "summary.csv", index=False
    )


if __name__ == "__main__":
    main()
