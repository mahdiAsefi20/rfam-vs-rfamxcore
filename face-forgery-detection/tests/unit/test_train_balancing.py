import torch
from omegaconf import OmegaConf
from torch.utils.data import TensorDataset

# NOTE: `src.train` (not plain `train`) — the deprecated root train.py shadows
# the module name under pytest's sys.path layout.
from src.train import (
    STRATIFIED_DEFAULT_WEIGHTS,
    UNSTRATIFIED_DEFAULT_WEIGHTS,
    _build_losses,
    _build_train_loader,
    apply_class_weight_defaults,
    is_stratified_sampler,
)


def _cfg(sampler=None):
    training = {"batch_size": 4, "num_workers": 0}
    if sampler is not None:
        training["sampler"] = sampler
    return OmegaConf.create({"training": training})


def _loss_cfg(entries):
    return OmegaConf.create({"loss": entries})


class TestSamplerMode:
    def test_default_is_stratified(self):
        assert is_stratified_sampler(_cfg()) is True

    def test_explicit_stratified(self):
        assert is_stratified_sampler(_cfg(sampler="stratified")) is True

    def test_explicit_random_is_unstratified(self):
        assert is_stratified_sampler(_cfg(sampler="random")) is False

    def test_plain_dict_config(self):
        assert is_stratified_sampler({"training": {"batch_size": 4}}) is True
        assert is_stratified_sampler({"training": {"sampler": "random"}}) is False


class TestClassWeightDefaults:
    def test_stratified_defaults_neutral_when_omitted(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0}])
        apply_class_weight_defaults(list(cfg.loss), stratified=True)
        assert cfg.loss[0].real_weight == 1.0
        assert cfg.loss[0].fake_weight == 1.0

    def test_stratified_preserves_explicit_weights(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0, "real_weight": 4.0, "fake_weight": 1.0}])
        apply_class_weight_defaults(list(cfg.loss), stratified=True)
        assert cfg.loss[0].real_weight == 4.0
        assert cfg.loss[0].fake_weight == 1.0

    def test_stratified_preserves_explicit_neutral(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0, "real_weight": 1.0, "fake_weight": 1.0}])
        apply_class_weight_defaults(list(cfg.loss), stratified=True)
        assert (cfg.loss[0].real_weight, cfg.loss[0].fake_weight) == (1.0, 1.0)

    def test_unstratified_defaults_legacy_when_omitted(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0}])
        apply_class_weight_defaults(list(cfg.loss), stratified=False)
        assert cfg.loss[0].real_weight == 4.0
        assert cfg.loss[0].fake_weight == 1.0

    def test_unstratified_preserves_explicit_neutral(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0, "real_weight": 1.0, "fake_weight": 1.0}])
        apply_class_weight_defaults(list(cfg.loss), stratified=False)
        assert (cfg.loss[0].real_weight, cfg.loss[0].fake_weight) == (1.0, 1.0)

    def test_focal_follows_same_rule(self):
        stratified_cfg = _loss_cfg([{"name": "focal", "weight": 1.0}])
        apply_class_weight_defaults(list(stratified_cfg.loss), stratified=True)
        assert (stratified_cfg.loss[0].real_weight, stratified_cfg.loss[0].fake_weight) == (
            1.0,
            1.0,
        )

        random_cfg = _loss_cfg([{"name": "focal", "weight": 1.0}])
        apply_class_weight_defaults(list(random_cfg.loss), stratified=False)
        assert (random_cfg.loss[0].real_weight, random_cfg.loss[0].fake_weight) == (4.0, 1.0)

    def test_non_classification_losses_untouched(self):
        cfg = _loss_cfg(
            [
                {"name": "ce", "weight": 1.0},
                {"name": "consistency_cos", "weight": 2.0},
                {"name": "similarity_mse", "weight": 10.0},
            ]
        )
        apply_class_weight_defaults(list(cfg.loss), stratified=True)
        assert "real_weight" not in cfg.loss[1]
        assert "fake_weight" not in cfg.loss[1]
        assert "real_weight" not in cfg.loss[2]

    def test_partial_explicit_keys_only_fill_missing(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0, "real_weight": 4.0}])
        apply_class_weight_defaults(list(cfg.loss), stratified=True)
        assert cfg.loss[0].real_weight == 4.0
        assert cfg.loss[0].fake_weight == 1.0

    def test_default_constants(self):
        assert STRATIFIED_DEFAULT_WEIGHTS == (1.0, 1.0)
        assert UNSTRATIFIED_DEFAULT_WEIGHTS == (4.0, 1.0)


class TestBuildLosses:
    def test_stratified_build_uses_neutral_weights(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0}])
        composite = _build_losses(cfg, stratified=True)
        ce = composite.loss_modules["ce"]
        assert (ce.real_weight, ce.fake_weight) == (1.0, 1.0)

    def test_unstratified_build_uses_legacy_weights(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0}])
        composite = _build_losses(cfg, stratified=False)
        ce = composite.loss_modules["ce"]
        assert (ce.real_weight, ce.fake_weight) == (4.0, 1.0)

    def test_build_preserves_explicit_weights(self):
        cfg = _loss_cfg([{"name": "ce", "weight": 1.0, "real_weight": 4.0, "fake_weight": 1.0}])
        composite = _build_losses(cfg, stratified=True)
        ce = composite.loss_modules["ce"]
        assert (ce.real_weight, ce.fake_weight) == (4.0, 1.0)


def _toy_dataset():
    # 8 real (label 0) + 8 fake (label 1) trivial samples.
    xs = torch.randn(16, 4)
    ys = torch.tensor([0] * 8 + [1] * 8)
    return TensorDataset(xs, ys), [0] * 8 + [1] * 8


class TestBuildTrainLoader:
    def test_stratified_loader_yields_balanced_batches(self):
        dataset, labels = _toy_dataset()
        loader = _build_train_loader(dataset, labels, _cfg())
        for batch in loader:
            _, batch_labels = batch
            assert batch_labels.tolist().count(0) == batch_labels.tolist().count(1)

    def test_stratified_loader_covers_all_samples(self):
        dataset, labels = _toy_dataset()
        loader = _build_train_loader(dataset, labels, _cfg(sampler="stratified"))
        seen = 0
        for batch in loader:
            seen += len(batch[0])
        assert seen == len(dataset)

    def test_random_loader_loads_all_samples(self):
        dataset, labels = _toy_dataset()
        loader = _build_train_loader(dataset, labels, _cfg(sampler="random"))
        seen = 0
        for batch in loader:
            seen += len(batch[0])
        assert seen == len(dataset)
