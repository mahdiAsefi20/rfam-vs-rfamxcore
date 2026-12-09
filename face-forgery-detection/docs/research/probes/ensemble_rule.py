"""Phase C / C0.4: choose and freeze a checkpoint-averaging rule on the LOMO hold-out.

The plan pre-registers three averaging candidates and one baseline:

    val_selected  the single epoch with the best in-domain validation AUC
    pair_5_10     mean of epochs 5 and 10 (the periodic checkpoints)
    triple_5_8_10 mean of epochs 5, 8 and 10
    plateau       mean of every distinct epoch whose validation AUC is within
                  ``TOLERANCE`` of the run's best

The candidate set is fixed here, before any hold-out number is read. The best
candidate by hold-out frame AUC is frozen, then compared with a paired,
video-clustered bootstrap against the validation-selected single checkpoint.

Run from the repo root:

    PYTHONPATH=src /home/mahdi/miniconda3/envs/rfam/bin/python \
        docs/research/probes/ensemble_rule.py \
        --checkpoints checkpoints/lomo_NT \
        --reports outputs/lomo_nt_phaseA_ep1.json \
                  outputs/lomo_nt_phaseA_ep2.json \
                  outputs/lomo_nt_phaseA_ep5.json \
                  outputs/lomo_nt_phaseA_selected.json \
                  outputs/lomo_nt_phaseA_ep10.json \
        --benchmark lomo_holdout \
        --out outputs/phaseC_ensemble_rule.json
"""

import argparse
import glob
import json
import os
from collections import OrderedDict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

#: Declared a priori; used by the ``plateau`` candidate only.
TOLERANCE = 0.002

#: Display epoch (1-based) -> candidate membership, fixed before reading labels.
NAMED_CANDIDATES = {
    "pair_5_10": (5, 10),
    "triple_5_8_10": (5, 8, 10),
}


def read_checkpoints(directory):
    """Return distinct epochs with their validation AUC, best first."""
    by_epoch = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.pth"))):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        epoch = int(ck.get("epoch", -1))
        if epoch in by_epoch:
            continue
        by_epoch[epoch] = {
            "epoch": epoch,
            "display_epoch": epoch + 1,
            "val_auc": float(ck.get("val_auc", float("nan"))),
            "path": path,
        }
    rows = sorted(by_epoch.values(), key=lambda r: (-r["val_auc"], r["epoch"]))
    best = rows[0]["val_auc"]
    for row in rows:
        row["in_plateau"] = bool(row["val_auc"] >= best - TOLERANCE)
    return rows


def load_predictions(path, benchmark):
    payload = json.load(open(path))
    report = payload["benchmarks"][benchmark]
    rows = report["predictions"]
    ckpt = torch.load(payload["checkpoint"], map_location="cpu", weights_only=False)
    return {
        "checkpoint": payload["checkpoint"],
        "scores": {row["path"]: float(row["score"]) for row in rows},
        "labels": {row["path"]: int(row["label"]) for row in rows},
        "video_of": {row["path"]: os.path.dirname(row["path"]) for row in rows},
        "epoch": int(ckpt.get("epoch", -1)),
    }


def frames_to_videos(paths, labels, video_of, score_of):
    buckets = OrderedDict()
    for path in paths:
        bucket = buckets.setdefault(video_of[path], [labels[path], []])
        bucket[1].append(score_of[path])
    keys = list(buckets)
    y = np.array([buckets[k][0] for k in keys], dtype=float)
    s = np.array([float(np.mean(buckets[k][1])) for k in keys])
    return keys, y, s


def evaluate(paths, labels, video_of, scores, video_keys):
    frame_y = np.array([labels[p] for p in paths], dtype=float)
    frame_s = np.array([scores[p] for p in paths], dtype=float)
    keys, video_y, video_s = frames_to_videos(paths, labels, video_of, scores)
    order = {k: i for i, k in enumerate(video_keys)}
    video_y = np.array([video_y[order[k]] for k in keys])
    video_s = np.array([video_s[order[k]] for k in keys])
    return {
        "frame_auc": float(roc_auc_score(frame_y, frame_s)),
        "video_auc": float(roc_auc_score(video_y, video_s)),
    }


def paired_bootstrap(paths, labels, video_of, scores_a, scores_b,
                     n=5000, seed=0):
    """Resample videos with replacement; report both AUC deltas."""
    video_keys = list(OrderedDict.fromkeys(video_of[p] for p in paths))
    video_index = {k: i for i, k in enumerate(video_keys)}
    a = np.array([scores_a[p] for p in paths], dtype=float)
    b = np.array([scores_b[p] for p in paths], dtype=float)
    y = np.array([labels[p] for p in paths], dtype=float)
    vid_of_frame = np.array([video_index[video_of[p]] for p in paths])
    vkeys = np.array(video_keys)

    # Precompute per-video frame indices once.
    frames_of = {i: np.flatnonzero(vid_of_frame == i) for i in range(len(vkeys))}
    vlabel = np.array([y[frames_of[i][0]] for i in range(len(vkeys))], dtype=float)

    rng = np.random.default_rng(seed)
    d_frame, d_video = [], []
    for _ in range(n):
        pick = rng.integers(0, len(vkeys), len(vkeys))
        mask = np.isin(vid_of_frame, pick)
        if y[mask].min() == y[mask].max():
            continue
        d_frame.append(roc_auc_score(y[mask], a[mask]) - roc_auc_score(y[mask], b[mask]))
        vy = vlabel[pick]
        if len(set(vy)) < 2:
            continue
        va = np.array([a[frames_of[i]].mean() for i in pick])
        vb = np.array([b[frames_of[i]].mean() for i in pick])
        d_video.append(roc_auc_score(vy, va) - roc_auc_score(vy, vb))

    out = {}
    for name, arr in (("frame", d_frame), ("video", d_video)):
        arr = np.asarray(arr)
        out[name] = {
            "delta": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "p_two_sided": float(min(1.0, 2 * min((arr <= 0).mean(), (arr >= 0).mean()))),
        }
    return out


def mean_scores(paths, reports, epochs):
    return {p: float(np.mean([reports[e]["scores"][p] for e in epochs])) for p in paths}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True)
    ap.add_argument("--reports", nargs="+", required=True)
    ap.add_argument("--benchmark", default="lomo_holdout")
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpts = read_checkpoints(args.checkpoints)
    display_to_index = {c["display_epoch"]: c["epoch"] for c in ckpts}
    reports = {r["epoch"]: r for r in
               (load_predictions(p, args.benchmark) for p in args.reports)}

    paths = list(next(iter(reports.values()))["scores"])
    for r in reports.values():
        if list(r["scores"]) != paths:
            raise SystemExit("reports do not cover the same frames in the same order")
    labels = reports[paths and next(iter(reports))]["labels"]
    video_of = next(iter(reports.values()))["video_of"]
    video_keys = list(OrderedDict.fromkeys(video_of[p] for p in paths))

    best_epoch = ckpts[0]["epoch"]
    plateau = [c["epoch"] for c in ckpts if c["in_plateau"]]
    missing = [e for e in set(plateau + [best_epoch]) if e not in reports]
    if missing:
        raise SystemExit(f"needed epochs without a saved prediction report: {missing}")

    candidates = {"val_selected": [best_epoch]}
    for name, display in NAMED_CANDIDATES.items():
        epochs = [display_to_index[d] for d in display]
        if all(e in reports for e in epochs):
            candidates[name] = epochs
    candidates["plateau"] = plateau

    scores = {name: mean_scores(paths, reports, epochs)
              for name, epochs in candidates.items()}
    table = []
    for name, epochs in candidates.items():
        row = {
            "name": name,
            "epochs": [reports[e]["epoch"] + 1 for e in epochs],
            "n_members": len(epochs),
            **evaluate(paths, labels, video_of, scores[name], video_keys),
        }
        table.append(row)

    # Decision metric fixed by the plan: hold-out frame AUC.
    winner = max(table, key=lambda r: r["frame_auc"])
    frozen = scores[winner["name"]]
    baseline = scores["val_selected"]
    diff = paired_bootstrap(paths, labels, video_of, frozen, baseline,
                            n=args.n_bootstrap, seed=args.seed)

    report = {
        "rule": {
            "decision_metric": "hold-out frame AUC",
            "candidate_set_frozen_before_reading_holdout": True,
            "plateau_tolerance_val_auc": TOLERANCE,
            "frame_score": "mean of member fake probabilities",
            "video_score": "mean of frozen frame scores per video",
            "frozen_rule": winner["name"],
            "frozen_epochs": winner["epochs"],
        },
        "candidates": table,
        "frozen_minus_val_selected": diff,
        "val_selected_epoch": best_epoch + 1,
        "n_frames": len(paths),
        "n_videos": len(video_keys),
        "benchmark": args.benchmark,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"{'candidate':16s} {'epochs':22s} {'frame':>7s} {'video':>7s}")
    for row in table:
        print(f"{row['name']:16s} {str(row['epochs']):22s} "
              f"{row['frame_auc']:.4f} {row['video_auc']:.4f}")
    print(f"\nfrozen rule: {winner['name']} {winner['epochs']}")
    print(f"delta vs val-selected  frame {diff['frame']['delta']:+.4f} "
          f"[{diff['frame']['ci95'][0]:+.4f}, {diff['frame']['ci95'][1]:+.4f}] "
          f"p={diff['frame']['p_two_sided']:.3f}")
    print(f"delta vs val-selected  video {diff['video']['delta']:+.4f} "
          f"[{diff['video']['ci95'][0]:+.4f}, {diff['video']['ci95'][1]:+.4f}] "
          f"p={diff['video']['p_two_sided']:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
