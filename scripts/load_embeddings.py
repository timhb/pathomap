"""Load pooled slide embeddings on the node that runs a downstream task; a template to copy into your job.

    uv run --no-sync python scripts/load_embeddings.py --encoder virchow2 --pooling mean --organ lung
    uv run --no-sync python scripts/load_embeddings.py --encoder conch_v15 --pooling max --out $TMPDIR/conch_max.npz

Stages the encoder's Lance dataset (embeddings/lance/<encoder>.lance, from `pathomap pool export`) to
node-local disk, loads one pooling with the slide table aligned to it, optionally keeps one organ group
and/or H&E slides only, prints what it loaded and optionally saves it as .npz. Replace the end of main()
with your downstream code: `X` is [n, dim] float32 and `meta` has one row per row of X.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from pathomap import embeddings, registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoder", required=True, choices=list(registry.ENCODERS))
    parser.add_argument("--pooling", required=True, choices=list(registry.POOLINGS))
    parser.add_argument("--organ", choices=list(registry.ORGANS), help="keep one organ group (default: every slide)")
    parser.add_argument("--he-only", action="store_true", help="keep slides the stain classifier calls H&E")
    parser.add_argument("--no-stage", action="store_true", help="read from the shared filesystem instead of a local copy")
    parser.add_argument("--stage-dir", type=Path, default=embeddings.node_local_dir(),
                        help="local copy location (default: $TMPDIR/pathomap, else /tmp/$USER/pathomap)")
    parser.add_argument("--out", type=Path, help="also save X, slide_ids and the label columns as .npz")
    args = parser.parse_args()

    t0 = time.time()
    emb = embeddings.load(args.encoder, args.pooling, with_slides=True,
                          stage_dir=None if args.no_stage else args.stage_dir)
    X, meta = emb.X, emb.slides
    print(f"loaded {args.encoder}/{args.pooling}: {X.shape[0]:,} slides x {X.shape[1]} in {time.time() - t0:.1f}s")

    keep = np.ones(len(meta), dtype=bool)
    if args.organ:
        keep &= (meta.organ == args.organ).fillna(False).to_numpy()
    if args.he_only:
        keep &= (meta.stain_pred == "he").fillna(False).to_numpy()
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    print(f"kept {len(X):,} slides from {meta.champs_deid.nunique():,} cases")
    for column in ("organ", "stain_pred", "country", "sex", "age_group", "scanner"):
        counts = meta[column].fillna("<NA>").value_counts()
        print(f"  {column}: " + ", ".join(f"{k} {v:,}" for k, v in counts.head(8).items()))

    if args.out:
        labels = {c: meta[c].fillna("").to_numpy(dtype=str) for c in
                  ("champs_deid", "organ", "stain_pred", "country", "sex", "age_group", "scanner")}
        np.savez(args.out, X=X, slide_ids=meta.slide_id.to_numpy(dtype=str), **labels)
        print(f"wrote {args.out}")

    # Downstream code goes here: X [n, dim] float32, meta one row per row of X.


if __name__ == "__main__":
    main()
