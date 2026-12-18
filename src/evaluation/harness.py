"""Multi-benchmark evaluation protocol (roadmap opportunity #1).

Every benchmark is reported at two levels:

* frame level: AUC, EER, TPR at fixed FPR, accuracy;
* video level: the primary metric. Frame scores are averaged inside each
  video folder before computing AUC/EER/TPR, so long videos cannot dominate.

Confidence intervals use a cluster bootstrap over videos.  Frame metrics
resample whole videos too, which respects the correlation between frames of
the same video and is the defensible choice for cross-dataset claims.
"""

import json
import os
from collections import OrderedDict

import numpy as np
import torch

from evaluation.metrics import compute_accuracy, compute_auc, compute_eer, compute_tpr_at_fpr


def _softmax_np(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def score_loader_with_paths(model, loader, device, training_mode):
    """Score every frame and keep ``(path, label, P(fake))`` triplets."""
    was_training = model.training
    model.eval()
    paths, labels, scores = [], [], []
    with torch.no_grad():
        for batch in loader:
            rgb = batch[0].to(device)
            freq = batch[1].to(device)
            if training_mode == "rfam_core":
                output = model(rgb, freq, doubled=False)
            else:
                output = model(rgb, freq)
            logits = output["logits"].detach().cpu().numpy()
            batch_labels = batch[2]
            if torch.is_tensor(batch_labels):
                batch_labels = batch_labels.detach().cpu().numpy()
            batch_labels = np.asarray(batch_labels, dtype=np.float64).ravel()
            fake_prob = _softmax_np(logits)[:, 1]

            frame_paths = None
            for item in reversed(batch[3:]):
                if isinstance(item, (list, tuple)):
                    frame_paths = list(item)
                    break
                if isinstance(item, str):
                    frame_paths = [item]
                    break
            if frame_paths is None:
                frame_paths = [f"frame_{len(paths) + i}" for i in range(len(batch_labels))]

            paths.extend(frame_paths)
            labels.extend(batch_labels.tolist())
            scores.extend(fake_prob.tolist())
    if was_training:
        model.train()
    return paths, np.asarray(labels, dtype=np.float64), np.asarray(scores, dtype=np.float64)


def video_keys(paths):
    """One key per video: the frame's parent directory."""
    return np.asarray([os.path.dirname(os.path.normpath(p)) for p in paths])


def aggregate_video_scores(groups, labels, scores):
    """Average frame scores inside each video folder.

    Returns ``(video_keys, video_labels, video_scores)`` ordered by first
    appearance.  A folder with mixed labels (should not happen for FF++,
    Celeb-DF or DFDC layouts) gets the mean label; the caller can inspect
    ``n_mixed`` if needed.
    """
    grouped = OrderedDict()
    for group, label, score in zip(groups, labels, scores):
        entry = grouped.setdefault(group, [0.0, 0.0, 0])
        entry[0] += float(score)
        entry[1] += float(label)
        entry[2] += 1
    keys, video_labels, video_scores = [], [], []
    for key, (score_sum, label_sum, count) in grouped.items():
        keys.append(key)
        video_labels.append(label_sum / count)
        video_scores.append(score_sum / count)
    return np.asarray(keys), np.asarray(video_labels), np.asarray(video_scores)


def _metric_values(labels, scores):
    tpr = compute_tpr_at_fpr(scores, labels)
    values = {
        "auc": compute_auc(scores, labels),
        "eer": compute_eer(scores, labels),
        "acc": compute_accuracy(scores, labels),
    }
    for threshold, value in tpr.items():
        values[f"tpr@fpr={threshold:g}"] = value
    return values


def bootstrap_ci(labels, scores, groups, metric_fn, n_bootstrap=1000,
                 confidence=0.95, seed=42):
    """Cluster bootstrap over ``groups`` (videos) for one scalar metric."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2 or n_bootstrap <= 0:
        return [None, None]

    indices_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    rng = np.random.RandomState(seed)
    samples = []
    for _ in range(int(n_bootstrap)):
        chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([indices_by_group[g] for g in chosen])
        sub_labels = labels[idx]
        if len(np.unique(sub_labels)) < 2:
            continue
        try:
            value = float(metric_fn(scores[idx], sub_labels))
        except Exception:
            continue
        if np.isfinite(value):
            samples.append(value)
    if not samples:
        return [None, None]
    alpha = (1.0 - float(confidence)) / 2.0
    return [float(np.quantile(samples, alpha)), float(np.quantile(samples, 1.0 - alpha))]


def evaluate_predictions(paths, labels, scores, n_bootstrap=1000, seed=42):
    """Frame- and video-level metrics with cluster-bootstrap CIs."""
    groups = video_keys(paths)
    video_groups, video_labels, video_scores = aggregate_video_scores(groups, labels, scores)

    frame_metrics = _metric_values(labels, scores)
    video_metrics = _metric_values(video_labels, video_scores)

    frame_ci = {}
    video_ci = {}
    metric_fns = {
        "auc": compute_auc,
        "eer": compute_eer,
        "acc": compute_accuracy,
        "tpr": None,
    }
    for name in frame_metrics:
        if name.startswith("tpr@fpr="):
            threshold = float(name.split("=", 1)[1])

            def fn(scores_sub, labels_sub, t=threshold):
                return compute_tpr_at_fpr(scores_sub, labels_sub, (t,))[t]
        else:
            fn = metric_fns.get(name)
        if fn is None:
            continue
        frame_ci[name] = bootstrap_ci(
            labels, scores, groups, fn, n_bootstrap=n_bootstrap, seed=seed
        )
        video_ci[name] = bootstrap_ci(
            video_labels, video_scores, video_groups, fn, n_bootstrap=n_bootstrap, seed=seed
        )

    return {
        "frame": {
            **frame_metrics,
            "n_frames": int(len(labels)),
            "ci": frame_ci,
        },
        "video": {
            **video_metrics,
            "n_videos": int(len(video_labels)),
            "ci": video_ci,
        },
        "groups": video_groups.tolist(),
        "video_labels": video_labels.tolist(),
        "video_scores": video_scores.tolist(),
    }


def evaluate_dataset(model, dataset, device, training_mode, batch_size=16,
                     num_workers=0, n_bootstrap=1000, seed=42):
    """Build a deterministic loader, score it, and return the full report."""
    from torch.utils.data import DataLoader

    if hasattr(dataset, "return_paths"):
        dataset.return_paths = True
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    paths, labels, scores = score_loader_with_paths(model, loader, device, training_mode)
    report = evaluate_predictions(paths, labels, scores, n_bootstrap=n_bootstrap, seed=seed)
    report["predictions"] = [
        {"path": p, "label": int(label), "score": float(score)}
        for p, label, score in zip(paths, labels, scores)
    ]
    return report


def summarize(report):
    """Short human-readable line for logs."""
    frame = report["frame"]
    video = report["video"]
    return (
        f"frame auc={frame['auc']:.4f} eer={frame['eer']:.4f} n={frame['n_frames']} | "
        f"video auc={video['auc']:.4f} eer={video['eer']:.4f} n={video['n_videos']}"
    )


def save_report(path, report):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path
