import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_accuracy(predictions, labels):
    pred_idx = (predictions > 0.5).astype(np.int64)
    return float(np.mean(pred_idx == labels))


def compute_auc(predictions, labels):
    try:
        score = roc_auc_score(labels, predictions)
        if np.isnan(score):
            return 0.0
        return float(score)
    except Exception:
        return 0.0


def compute_tdr(predictions, labels, fpr_thresholds=(0.001, 0.0001)):
    try:
        fprs, tprs, _ = roc_curve(labels, predictions)
    except Exception:
        return {t: 0.0 for t in fpr_thresholds}
    tdr = {}
    for t in fpr_thresholds:
        idx = 0
        for i, fpr in enumerate(fprs):
            if fpr > t:
                break
            idx = i
        tdr[t] = float(tprs[idx])
    return tdr


def compute_eer(predictions, labels):
    """Equal error rate: the point where FPR and FNR cross.

    Returns 0.0 for a single-class or otherwise uncomputable input rather than
    raising, matching the other metric helpers.
    """
    try:
        fprs, tprs, _ = roc_curve(labels, predictions)
    except Exception:
        return 0.0
    fnrs = 1.0 - tprs
    idx = int(np.nanargmin(np.abs(fprs - fnrs)))
    return float((fprs[idx] + fnrs[idx]) / 2.0)


def compute_tpr_at_fpr(predictions, labels, fpr_thresholds=(0.001, 0.01, 0.1)):
    """TPR at fixed FPR operating points (interpolated ROC curve)."""
    try:
        fprs, tprs, _ = roc_curve(labels, predictions)
    except Exception:
        return {float(t): 0.0 for t in fpr_thresholds}
    result = {}
    for threshold in fpr_thresholds:
        idx = int(np.searchsorted(fprs, threshold, side="right") - 1)
        idx = max(0, min(idx, len(tprs) - 1))
        result[float(threshold)] = float(tprs[idx])
    return result


def compute_fake_prob_gap(predictions, labels):
    """Mean P(fake) per class and their gap.

    Returns ``{"p_fake_given_real": ..., "p_fake_given_fake": ..., "gap": ...}``
    with ``gap = P(fake|fake) - P(fake|real)``. A collapsed classifier
    (all-fake or all-real) scores gap ~ 0, while a discriminating one scores
    gap >> 0 — visible per epoch even when accuracy is fooled by a
    fake-majority prior. Missing classes yield 0.0 for that side.
    """
    predictions = np.asarray(predictions, dtype=float)
    labels = np.asarray(labels)
    real_scores = predictions[labels == 0]
    fake_scores = predictions[labels == 1]
    p_real = float(np.mean(real_scores)) if real_scores.size else 0.0
    p_fake = float(np.mean(fake_scores)) if fake_scores.size else 0.0
    return {
        "p_fake_given_real": p_real,
        "p_fake_given_fake": p_fake,
        "gap": p_fake - p_real,
    }


def evaluate_per_manipulation(inferencer, data_loaders):
    results = {}
    for manip, loader in data_loaders.items():
        metrics, _ = inferencer.run(loader)
        results[manip] = metrics
    return results


def cross_dataset_eval(inferencer, data_loader):
    metrics, predictions = inferencer.run(data_loader)
    return metrics, predictions
