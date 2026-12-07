#!/usr/bin/env python
"""Paired comparison of two ``src/evaluate.py`` reports on the same hold-out.

Frames inside a video are strongly correlated, so a plain frame-level
bootstrap is anticonservative.  This script resamples **videos** with
replacement and keeps all frames of each selected video, which gives valid
intervals for both the frame-level and the video-level AUC difference.

Usage (from the repo root):

    python scripts/compare_holdout_runs.py \
        --a outputs/lomo_nt_phaseA_selected.json --name-a phaseA_nt_ep8 \
        --b outputs/lomo_nt_phaseB_raw_selected.json --name-b phaseB_nt_ep10 \
        --out outputs/lomo_nt_phaseA_vs_phaseB.json

Both reports must be produced with ``--save-predictions`` and cover the same
frames (same split, same hold-out manipulation).
"""

import argparse
import json
import os
from collections import OrderedDict

import numpy as np
from sklearn.metrics import roc_auc_score


def load_report(path, benchmark="lomo_holdout"):
    with open(path) as handle:
        payload = json.load(handle)
    report = payload["benchmarks"][benchmark]
    rows = report["predictions"]
    scores = OrderedDict((row["path"], float(row["score"])) for row in rows)
    labels = {row["path"]: int(row["label"]) for row in rows}
    video_of = {row["path"]: os.path.dirname(row["path"]) for row in rows}
    return {
        "checkpoint": payload.get("checkpoint"),
        "use_ema": payload.get("use_ema"),
        "manipulation": report.get("manipulation"),
        "scores": scores,
        "labels": labels,
        "video_of": video_of,
        "frame_auc": report["frame"]["auc"],
        "video_auc": report["video"]["auc"],
    }


def video_table(paths, labels, video_of, score_of):
    """Return per-video keys, labels and mean frame scores."""
    buckets = OrderedDict()
    for path in paths:
        key = video_of[path]
        bucket = buckets.setdefault(key, [labels[path], []])
        bucket[1].append(score_of[path])
    keys = list(buckets)
    video_labels = np.array([buckets[k][0] for k in keys], dtype=float)
    video_scores = np.array([float(np.mean(buckets[k][1])) for k in keys])
    return keys, video_labels, video_scores


def frame_index(paths, video_of, video_keys):
    """Map each video key to the frame indices that belong to it."""
    index = {key: [] for key in video_keys}
    for position, path in enumerate(paths):
        index[video_of[path]].append(position)
    return [np.asarray(index[key], dtype=int) for key in video_keys]


def bootstrap_diff(frame_labels, frame_a, frame_b, frame_blocks,
                   video_labels, video_a, video_b, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    n_videos = len(video_labels)
    frame_diffs = np.empty(n_bootstrap)
    video_diffs = np.empty(n_bootstrap)
    for draw in range(n_bootstrap):
        pick = rng.integers(0, n_videos, n_videos)
        chosen_labels = video_labels[pick]
        # A resample with a single class makes AUC undefined; skip it.
        if np.unique(chosen_labels).size < 2:
            frame_diffs[draw] = video_diffs[draw] = np.nan
            continue
        video_diffs[draw] = roc_auc_score(
            chosen_labels, video_b[pick]
        ) - roc_auc_score(chosen_labels, video_a[pick])
        rows = np.concatenate([frame_blocks[i] for i in pick])
        labels = frame_labels[rows]
        if np.unique(labels).size < 2:
            frame_diffs[draw] = np.nan
            continue
        frame_diffs[draw] = roc_auc_score(
            labels, frame_b[rows]
        ) - roc_auc_score(labels, frame_a[rows])
    return frame_diffs, video_diffs


def summarise(name, point, draws):
    draws = draws[~np.isnan(draws)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "metric": name,
        "delta": round(float(point), 6),
        "ci95": [round(float(low), 6), round(float(high), 6)],
        "p_delta_gt_0": round(float(np.mean(draws > 0)), 4),
        "n_resamples": int(draws.size),
    }


def main():
    parser = argparse.ArgumentParser(description="Paired video-clustered comparison")
    parser.add_argument("--a", required=True, help="baseline report (JSON)")
    parser.add_argument("--b", required=True, help="candidate report (JSON)")
    parser.add_argument("--name-a", default="a")
    parser.add_argument("--name-b", default="b")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark", default="lomo_holdout",
                        help="benchmark key inside the report (lomo_holdout, celebdf_test, ...)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    run_a = load_report(args.a, args.benchmark)
    run_b = load_report(args.b, args.benchmark)
    paths = list(run_a["scores"])
    if set(paths) != set(run_b["scores"]):
        raise SystemExit("reports do not cover the same frames")
    if (args.benchmark == "lomo_holdout"
            and run_a["manipulation"] != run_b["manipulation"]):
        raise SystemExit("reports use different hold-out manipulations")

    labels = run_a["labels"]
    video_of = run_a["video_of"]
    frame_labels = np.array([labels[p] for p in paths], dtype=float)
    frame_a = np.array([run_a["scores"][p] for p in paths])
    frame_b = np.array([run_b["scores"][p] for p in paths])

    keys, video_labels, video_a = video_table(
        paths, labels, video_of, run_a["scores"]
    )
    _, _, video_b = video_table(paths, labels, video_of, run_b["scores"])
    frame_blocks = frame_index(paths, video_of, keys)

    frame_diffs, video_diffs = bootstrap_diff(
        frame_labels, frame_a, frame_b, frame_blocks,
        video_labels, video_a, video_b,
        args.n_bootstrap, args.seed,
    )

    frame_point = roc_auc_score(frame_labels, frame_b) - roc_auc_score(
        frame_labels, frame_a
    )
    video_point = roc_auc_score(video_labels, video_b) - roc_auc_score(
        video_labels, video_a
    )

    # Descriptive: how often does the candidate win inside a single video?
    per_video = []
    for block in frame_blocks:
        y = frame_labels[block]
        if np.unique(y).size < 2:
            continue
        per_video.append(
            roc_auc_score(y, frame_b[block]) - roc_auc_score(y, frame_a[block])
        )
    per_video = np.asarray(per_video, dtype=float)
    if per_video.size:
        per_video_summary = {
            "n_videos": int(per_video.size),
            "mean_delta": round(float(per_video.mean()), 6),
            "median_delta": round(float(np.median(per_video)), 6),
            "fraction_b_better": round(float(np.mean(per_video > 0)), 4),
        }
    else:
        # Single-class videos (every FF++ hold-out folder is all fake) make
        # within-video AUC undefined; the clustered intervals above still hold.
        per_video_summary = {"n_videos": 0, "note": "no video has both classes"}

    payload = {
        "a": {"name": args.name_a, "report": os.path.abspath(args.a),
              "checkpoint": run_a["checkpoint"], "use_ema": run_a["use_ema"],
              "frame_auc": run_a["frame_auc"], "video_auc": run_a["video_auc"]},
        "b": {"name": args.name_b, "report": os.path.abspath(args.b),
              "checkpoint": run_b["checkpoint"], "use_ema": run_b["use_ema"],
              "frame_auc": run_b["frame_auc"], "video_auc": run_b["video_auc"]},
        "manipulation": run_a["manipulation"],
        "n_frames": int(frame_labels.size),
        "n_videos": int(video_labels.size),
        "bootstrap": "videos resampled with replacement, all frames kept",
        "frame": summarise("frame_auc_diff (b - a)", frame_point, frame_diffs),
        "video": summarise("video_auc_diff (b - a)", video_point, video_diffs),
        "per_video_frame_wins": per_video_summary,
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)

    print(f"{args.benchmark}: {frame_labels.size} frames, "
          f"{video_labels.size} videos")
    print(f"frame AUC  {args.name_a}={run_a['frame_auc']:.4f}  "
          f"{args.name_b}={run_b['frame_auc']:.4f}  "
          f"delta={frame_point:+.4f} {payload['frame']['ci95']}")
    print(f"video AUC  {args.name_a}={run_a['video_auc']:.4f}  "
          f"{args.name_b}={run_b['video_auc']:.4f}  "
          f"delta={video_point:+.4f} {payload['video']['ci95']}")
    if per_video.size:
        print(f"per-video frame delta: mean {per_video.mean():+.4f}, "
              f"{100 * np.mean(per_video > 0):.1f}% of videos better")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
