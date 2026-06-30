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


def evaluate_per_manipulation(inferencer, data_loaders):
    results = {}
    for manip, loader in data_loaders.items():
        metrics, _ = inferencer.run(loader)
        results[manip] = metrics
    return results


def cross_dataset_eval(inferencer, data_loader):
    metrics, predictions = inferencer.run(data_loader)
    return metrics, predictions
