"""Phase C / roadmap gate G0: does in-domain validation AUC rank checkpoints
the same way Celeb-DF does?

Decision D2: Spearman rho < 0.5 means selection by val AUC is not defensible
for the final checkpoint, and the rule becomes a fixed budget plus plateau
averaging.

Numbers are read from the experiment logs and the saved Celeb-DF reports, so
this script never re-runs the GPU. Run from the repo root:

    /home/mahdi/miniconda3/envs/rfam/bin/python \
        docs/research/probes/probe_selection_correlation.py \
        --out outputs/phaseC_selection_correlation.json
"""

import argparse
import glob
import json
import os
import re

import numpy as np

# Final all-data run: (epoch, in-domain val AUC, Celeb report file)
FINAL_RUN = [
    (4, 0.9849, "outputs/celebdf_freq_all_ep4.json"),
    (5, 0.9848, "outputs/celebdf_freq_all_ep5.json"),
    (6, 0.9750, "outputs/celebdf_freq_all_ep6.json"),
    (10, 0.9857, "outputs/celebdf_freq_all_ep10.json"),
    (13, 0.9886, "outputs/celebdf_freq_all_selected13.json"),
    (15, 0.9879, "outputs/celebdf_freq_all_ep15.json"),
    (18, 0.9869, "outputs/celebdf_freq_all_ep18.json"),
    (20, 0.9858, "outputs/celebdf_freq_all_ep20.json"),
]

# Phase A NT fold: val AUC parsed from the training log, Celeb from saved reports.
NT_FOLD = [
    (5, 0.9926, "outputs/celebdf_nt_phaseA_ep5.json"),
    (8, 0.9935, "outputs/celebdf_nt_phaseA_ep8.json"),
    (10, 0.9921, "outputs/celebdf_nt_phaseA_ep10.json"),
]


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denom) if denom else float("nan")


def perm_p(x, y, rho, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    count = 0
    for _ in range(n):
        if abs(spearman(x, rng.permutation(y))) >= abs(rho):
            count += 1
    return (count + 1) / (n + 1)


def load_celeb(path):
    with open(path) as f:
        d = json.load(f)
    b = d["benchmarks"]["celebdf_test"]
    return float(b["frame"]["auc"]), float(b["video"]["auc"])


def block(name, rows):
    val = [r[1] for r in rows]
    frame, video = [], []
    for _, _, p in rows:
        f, v = load_celeb(p)
        frame.append(f)
        video.append(v)
    rho_f = spearman(val, frame)
    rho_v = spearman(val, video)
    return {
        "name": name,
        "epochs": [r[0] for r in rows],
        "val_auc": val,
        "frame_auc": frame,
        "video_auc": video,
        "spearman_val_vs_frame": rho_f,
        "spearman_val_vs_video": rho_v,
        "perm_p_frame": perm_p(val, frame, rho_f),
        "perm_p_video": perm_p(val, video, rho_v),
        "argmax_val_epoch": int(np.argmax(val)),
        "argmax_frame_epoch": int(np.argmax(frame)),
        "argmax_val_frame_auc": frame[int(np.argmax(val))],
        "best_frame_auc": max(frame),
        "loss_from_best_if_selected_by_val": max(frame) - frame[int(np.argmax(val))],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/phaseC_selection_correlation.json")
    args = ap.parse_args()

    final = block("final_all_data_run", FINAL_RUN)
    nt = block("phaseA_NT_fold", NT_FOLD)

    report = {
        "threshold_rho": 0.5,
        "runs": [final, nt],
        "verdict": {
            "final_run_selection_defensible": abs(final["spearman_val_vs_frame"]) >= 0.5,
            "nt_fold_selection_defensible": abs(nt["spearman_val_vs_frame"]) >= 0.5,
            "d2_pass": abs(final["spearman_val_vs_frame"]) < 0.5,
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    for b in report["runs"]:
        print(f"\n== {b['name']} (n={len(b['epochs'])}) ==")
        print("  epoch :  val   frame  video")
        for e, v, fr, vi in zip(b["epochs"], b["val_auc"], b["frame_auc"], b["video_auc"]):
            print(f"  {e:5d} : {v:.4f} {fr:.4f} {vi:.4f}")
        print(f"  spearman val~frame = {b['spearman_val_vs_frame']:+.3f} "
              f"(perm p={b['perm_p_frame']:.3f})")
        print(f"  spearman val~video = {b['spearman_val_vs_video']:+.3f} "
              f"(perm p={b['perm_p_video']:.3f})")
        print(f"  val-selected epoch {b['epochs'][b['argmax_val_epoch']]} -> "
              f"frame {b['argmax_val_frame_auc']:.4f} "
              f"(best {b['best_frame_auc']:.4f}, gap {b['loss_from_best_if_selected_by_val']:.4f})")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
