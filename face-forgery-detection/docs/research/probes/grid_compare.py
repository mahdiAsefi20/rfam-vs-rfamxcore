#!/usr/bin/env python
"""Paired grid comparison: is run B better than run A on the matched epoch grid?

Scores are produced by ``eval_checkpoints_celebdf.py --save-scores``, one ``.npz``
per checkpoint. This script pairs the two runs epoch-by-epoch and, because a
single checkpoint is noise-limited (sigma ~= 2.6 AUC points on this benchmark),
reports the **mean over a fixed epoch grid** and a video-clustered bootstrap of
that mean difference.

Why the grid mean is the right statistic: epochs of the same run are highly
correlated, so averaging k checkpoints cuts the sampling error roughly by
sqrt(k) *without* needing independent seeds. Picking the best epoch instead
inflates the number by the expected max of k draws and is test-set selection.

Usage (from the repo root):

    python docs/research/probes/grid_compare.py \
        --baseline-dir outputs/celebdf_v2_scores \
        --new-dir      outputs/celebdf_v2_scores_full \
        --epochs 19 24 29 32

An epoch number that has no ``epoch_<n>_*`` file falls back to ``last`` (for the
final epoch of a run that stopped at a round number). Epochs are 1-based labels
as written in the checkpoint filenames.

Read-only; writes nothing.
"""

import argparse
import glob
import os

import numpy as np
from sklearn.metrics import roc_auc_score


def find_score(score_dir, epoch):
    """Resolve an epoch label to one .npz in score_dir, by filename prefix."""
    files = sorted(glob.glob(os.path.join(score_dir, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz files in {score_dir}")

    def tag(f):
        return os.path.splitext(os.path.basename(f))[0]

    for f in files:
        if tag(f) == f"epoch_{epoch}" or tag(f).startswith(f"epoch_{epoch}_"):
            return f
    # fallback: the run's final checkpoint
    for f in files:
        if tag(f) == "last":
            return f
    raise SystemExit(
        f"no score for epoch {epoch} in {score_dir}; have {[tag(f) for f in files]}"
    )


def load(path):
    d = np.load(path, allow_pickle=True)
    return {
        "scores": d["scores"].astype(np.float64),
        "labels": d["labels"].astype(int),
        "videos": d["videos"],
        "tag": os.path.splitext(os.path.basename(path))[0],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir", required=True)
    ap.add_argument("--new-dir", required=True)
    ap.add_argument("--epochs", type=int, nargs="+", default=[19, 24, 29, 32])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for e in args.epochs:
        b = load(find_score(args.baseline_dir, e))
        n = load(find_score(args.new_dir, e))
        assert np.array_equal(b["labels"], n["labels"]), f"label mismatch at epoch {e}"
        assert np.array_equal(b["videos"], n["videos"]), f"video order mismatch at epoch {e}"
        rows.append((e, b, n))

    labels, videos = rows[0][1]["labels"], rows[0][1]["videos"]
    uniq, inv = np.unique(videos, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(args.seed)

    print(f"{len(rows)} epochs {args.epochs}, {len(labels)} frames, "
          f"{len(uniq)} videos, {args.reps} bootstrap reps\n")

    hdr = (f"{'epoch':>6s} {'baseline':>10s} {'new':>10s} {'delta':>9s} "
           f"{'95% CI (video boot)':>22s} {'P(d>0)':>7s}")
    print(hdr)
    print("-" * len(hdr))

    base_aucs, new_aucs = [], []
    grid_deltas = np.empty(args.reps)

    for r in range(args.reps):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([groups[i] for i in pick])
        y = labels[idx]
        if len(np.unique(y)) < 2:
            grid_deltas[r] = np.nan
            continue
        ds = []
        for e, b, n in rows:
            ds.append(roc_auc_score(y, n["scores"][idx]) - roc_auc_score(y, b["scores"][idx]))
        grid_deltas[r] = float(np.mean(ds))

    for e, b, n in rows:
        ab = roc_auc_score(labels, b["scores"])
        an = roc_auc_score(labels, n["scores"])
        base_aucs.append(ab)
        new_aucs.append(an)

        # per-epoch CI, same resamples as above
        d = np.full(args.reps, np.nan)
        for r in range(args.reps):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([groups[i] for i in pick])
            y = labels[idx]
            if len(np.unique(y)) < 2:
                continue
            d[r] = roc_auc_score(y, n["scores"][idx]) - roc_auc_score(y, b["scores"][idx])
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        print(f"{e:>6d} {ab:10.4f} {an:10.4f} {an - ab:+9.4f} "
              f"{f'[{lo:+.4f}, {hi:+.4f}]':>22s} {np.nanmean(d > 0):7.3f}")

    mb = float(np.mean(base_aucs))
    mn = float(np.mean(new_aucs))
    grid_deltas = grid_deltas[~np.isnan(grid_deltas)]
    lo, hi = np.percentile(grid_deltas, [2.5, 97.5])

    print("-" * len(hdr))
    print(f"{'GRID':>6s} {mb:10.4f} {mn:10.4f} {mn - mb:+9.4f} "
          f"{f'[{lo:+.4f}, {hi:+.4f}]':>22s} {np.mean(grid_deltas > 0):7.3f}")
    print(f"\ngrid mean over {args.epochs}: baseline {mb:.4f} -> new {mn:.4f} "
          f"({mn - mb:+.4f}), 95% CI [{lo:+.4f}, {hi:+.4f}], "
          f"P(improvement) {np.mean(grid_deltas > 0):.3f}")
    print(f"resolved checkpoints: "
          f"{[(e, b['tag'], n['tag']) for e, b, n in rows]}")


if __name__ == "__main__":
    main()
