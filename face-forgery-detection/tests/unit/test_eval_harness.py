import numpy as np
import torch

from evaluation.harness import (
    aggregate_video_scores,
    bootstrap_ci,
    evaluate_predictions,
    score_loader_with_paths,
    video_keys,
)
from evaluation.metrics import compute_auc, compute_eer, compute_tpr_at_fpr


def test_eer_is_zero_for_perfect_separation():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert compute_eer(scores, labels) == 0.0


def test_tpr_at_fpr_operating_points():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    tpr = compute_tpr_at_fpr(scores, labels, fpr_thresholds=(0.0, 0.5, 1.0))
    assert tpr[0.0] == 1.0
    assert tpr[1.0] == 1.0


def test_video_aggregation_averages_frames_inside_folder():
    paths = ["/r/v1/a.png", "/r/v1/b.png", "/r/v2/a.png", "/r/v2/b.png"]
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    groups = video_keys(paths)
    keys, video_labels, video_scores = aggregate_video_scores(groups, labels, scores)
    assert list(keys) == ["/r/v1", "/r/v2"]
    assert np.allclose(video_scores, [0.15, 0.85])
    assert np.allclose(video_labels, [0.0, 1.0])


def test_bootstrap_ci_returns_bounds_and_skips_single_class():
    labels = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    low, high = bootstrap_ci(labels, scores, groups, compute_auc, n_bootstrap=50)
    assert low is not None and high is not None
    assert low <= high
    low, high = bootstrap_ci(labels, scores, groups, compute_auc, n_bootstrap=0)
    assert low is None and high is None


def test_evaluate_predictions_reports_frame_and_video_levels():
    paths = []
    labels = []
    scores = []
    for video, label, score in [
        ("/r/real1", 0, 0.1),
        ("/r/real2", 0, 0.2),
        ("/r/fake1", 1, 0.8),
        ("/r/fake2", 1, 0.9),
    ]:
        for frame in range(2):
            paths.append(f"{video}/{frame}.png")
            labels.append(label)
            scores.append(score + 0.01 * frame)
    report = evaluate_predictions(paths, np.array(labels), np.array(scores), n_bootstrap=20)
    assert report["frame"]["n_frames"] == 8
    assert report["video"]["n_videos"] == 4
    assert report["frame"]["auc"] == 1.0
    assert report["video"]["auc"] == 1.0
    assert set(report["frame"]["ci"]) >= {"auc", "eer"}
    assert report["video"]["ci"]["auc"][0] is not None


class _StubModel(torch.nn.Module):
    def forward(self, rgb, freq, doubled=False):
        value = rgb[:, 0, 0, 0]
        return {"logits": torch.stack([-value, value], dim=1)}


class _PathDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.items = [
            ("/r/real/a.png", 0, -1.0),
            ("/r/fake/b.png", 1, 1.0),
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label, value = self.items[idx]
        x = torch.full((3, 2, 2), value)
        return x, x.clone(), float(label), path


def test_score_loader_with_paths_reads_eval_tuple():
    loader = torch.utils.data.DataLoader(_PathDataset(), batch_size=2)
    paths, labels, scores = score_loader_with_paths(
        _StubModel(), loader, torch.device("cpu"), "rfam_core"
    )
    assert paths == ["/r/real/a.png", "/r/fake/b.png"]
    assert np.array_equal(labels, [0.0, 1.0])
    assert scores[0] < 0.5 < scores[1]
