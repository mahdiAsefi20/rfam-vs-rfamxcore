import numpy as np

from evaluation.metrics import (
    compute_accuracy,
    compute_auc,
    compute_tdr,
    cross_dataset_eval,
    evaluate_per_manipulation,
)


class TestComputeAccuracy:
    def test_perfect_accuracy(self):
        preds = np.array([0.1, 0.9, 0.2, 0.8])
        labels = np.array([0, 1, 0, 1])
        acc = compute_accuracy(preds, labels)
        assert acc == 1.0

    def test_half_accuracy(self):
        preds = np.array([0.1, 0.9, 0.9, 0.1])
        labels = np.array([0, 0, 0, 0])
        acc = compute_accuracy(preds, labels)
        assert acc == 0.5

    def test_all_wrong(self):
        preds = np.array([0.9, 0.1])
        labels = np.array([0, 1])
        acc = compute_accuracy(preds, labels)
        assert acc == 0.0


class TestComputeAUC:
    def test_perfect_separation(self):
        preds = np.array([0.0, 0.0, 1.0, 1.0])
        labels = np.array([0, 0, 1, 1])
        auc = compute_auc(preds, labels)
        assert auc == 1.0

    def test_random_guessing(self):
        rng = np.random.RandomState(42)
        preds = rng.rand(100)
        labels = rng.randint(0, 2, 100)
        auc = compute_auc(preds, labels)
        assert 0.3 <= auc <= 0.7

    def test_single_class_returns_zero(self):
        import warnings
        preds = np.array([0.1, 0.2, 0.3])
        labels = np.array([0, 0, 0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            auc = compute_auc(preds, labels)
        assert auc == 0.0


class TestComputeTDR:
    def test_perfect_detection(self):
        preds = np.array([0.0, 0.0, 1.0, 1.0])
        labels = np.array([0, 0, 1, 1])
        tdr = compute_tdr(preds, labels, fpr_thresholds=[0.001, 0.0001])
        assert tdr[0.001] > 0.5
        assert tdr[0.0001] > 0.5

    def test_returns_dict_with_thresholds(self):
        rng = np.random.RandomState(42)
        preds = rng.rand(100)
        labels = rng.randint(0, 2, 100)
        tdr = compute_tdr(preds, labels, fpr_thresholds=[0.001, 0.0001])
        assert isinstance(tdr, dict)
        assert 0.001 in tdr
        assert 0.0001 in tdr

    def test_custom_thresholds(self):
        rng = np.random.RandomState(42)
        preds = rng.rand(50)
        labels = rng.randint(0, 2, 50)
        tdr = compute_tdr(preds, labels, fpr_thresholds=[0.01, 0.05, 0.1])
        assert len(tdr) == 3
        for v in tdr.values():
            assert 0.0 <= v <= 1.0


class _MockInferencer:
    def __init__(self, metrics, predictions):
        self._metrics = metrics
        self._predictions = predictions

    def run(self, data_loader):
        return self._metrics, self._predictions


class TestEvaluatePerManipulation:
    def test_returns_dict_per_manipulation(self):
        inferencer = _MockInferencer(
            {"accuracy": 0.9, "auc": 0.95, "tdr": {0.001: 0.8, 0.0001: 0.7}},
            [],
        )
        loaders = {"DF": object(), "F2F": object(), "FS": object(), "NT": object()}
        results = evaluate_per_manipulation(inferencer, loaders)
        assert isinstance(results, dict)
        assert set(results.keys()) == {"DF", "F2F", "FS", "NT"}
        for manip_metrics in results.values():
            assert "accuracy" in manip_metrics
            assert "auc" in manip_metrics

    def test_empty_loaders(self):
        inferencer = _MockInferencer(
            {"accuracy": 0.0, "auc": 0.0, "tdr": {0.001: 0.0, 0.0001: 0.0}},
            [],
        )
        results = evaluate_per_manipulation(inferencer, {})
        assert results == {}


class TestCrossDatasetEval:
    def test_returns_metrics_and_predictions(self):
        expected_metrics = {"accuracy": 0.75, "auc": 0.80, "tdr": {0.001: 0.6, 0.0001: 0.5}}
        expected_preds = [("/path/img.png", 0.9, 1), ("/path/img2.png", 0.1, 0)]
        inferencer = _MockInferencer(expected_metrics, expected_preds)
        loader = object()
        metrics, predictions = cross_dataset_eval(inferencer, loader)
        assert metrics == expected_metrics
        assert predictions == expected_preds
