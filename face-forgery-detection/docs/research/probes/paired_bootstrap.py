#!/usr/bin/env python
"""Paired, video-clustered bootstrap over saved per-frame scores.

Usage (from the repo root):

    python docs/research/probes/paired_bootstrap.py outputs/celebdf_v2_scores \
        --baseline last

Compares every checkpoint in the directory against a baseline checkpoint on the
same frames, using a bootstrap that resamples *videos* (frames inside a video are
highly correlated, so resampling frames would understate the interval).

Read-only; no repo changes.
"""

import argparse
import glob
import os

import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y, s):
    return roc_auc_score(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score_dir")
    ap.add_argument("--baseline", default="last")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.score_dir, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz in {args.score_dir}")
    data = {}
    for f in files:
        tag = os.path.splitext(os.path.basename(f))[0]
        d = np.load(f, allow_pickle=True)
        data[tag] = {"scores": d["scores"], "labels": d["labels"], "videos": d["videos"]}

    tags = list(data)
    ref = data.get(args.baseline)
    if ref is None:
        raise SystemExit(f"baseline {args.baseline!r} not found; have {tags}")

    labels = ref["labels"].astype(int)
    videos = ref["videos"]
    for t in tags:
        assert np.array_equal(data[t]["labels"].astype(int), labels), f"label mismatch in {t}"
        assert np.array_equal(data[t]["videos"], videos), f"video order mismatch in {t}"

    uniq, inv = np.unique(videos, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(args.seed)

    print(f"{len(tags)} checkpoints, {len(labels)} frames, {len(uniq)} videos, "
          f"{args.reps} bootstrap reps\n")
    header = f"{'checkpoint':40s} {'frame AUC':>9s} {'Δ vs base':>10s} {'95% CI (video boot)':>22s} {'P(Δ>0)':>7s}"
    print(header)
    print("-" * len(header))

    base_scores = ref["scores"]
    base_auc = auc(labels, base_scores)

    for t in tags:
        s = data[t]["scores"]
        a = auc(labels, s)
        deltas = np.empty(args.reps)
        for r in range(args.reps):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([groups[i] for i in pick])
            deltas[r] = auc(labels[idx], s[idx]) - auc(labels[idx], base_scores[idx])
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        ci = f"[{lo:+.4f}, {hi:+.4f}]"
        print(f"{t:40s} {a:9.4f} {a - base_auc:+10.4f} {ci:>22s} "
              f"{np.mean(deltas > 0):7.3f}")


if __name__ == "__main__":
    main()
