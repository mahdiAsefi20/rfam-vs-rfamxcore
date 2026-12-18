import argparse
import os

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

import models.backbones  # noqa: F401 — triggers registry registration
import models.fusion  # noqa: F401
from config import (
    CLASSIFICATION_LOSS_NAMES,
    STRATIFIED_SAMPLER,
    load_config,
    validate_config,
)
from datasets import FFppDataset
from datasets.ff import resolve_manipulations
from evaluation.metrics import (
    compute_accuracy,
    compute_auc,
    compute_fake_prob_gap,
    compute_tdr,
)
from frequency.dct import FrequencyCue
from losses.composite import LossComposite
from models.detector import Detector
from registry import BACKBONES, FUSIONS
from trainer.common import (
    EarlyStopping,
    StratifiedBatchSampler,
    save_checkpoint,
    seed_everything,
)
from trainer.ema import ModelEMA
from trainer.rfam_core_trainer import RFAMxCORETrainer
from trainer.rfam_trainer import RFAMTrainer
from transforms.augmentations import (
    get_augmentation,
    get_balance_augmentation,
    get_normalize,
)
from transforms.two_transform import TwoTransform

try:
    import mlflow

    _MLFLOW_AVAILABLE = True
except ImportError:
    _MLFLOW_AVAILABLE = False


#: Default (real, fake) classification weights per sampler mode, applied only
#: when the loss entry does not set them explicitly.
#: Precedence (highest first): explicit loss.real_weight/loss.fake_weight in the
#: config (YAML or CLI override) > sampler default below > loss-class default.
#: The stratified sampler already yields 50/50 batches, so its default is
#: neutral; the legacy (4, 1) default is kept only for unstratified batches.
STRATIFIED_DEFAULT_WEIGHTS = (1.0, 1.0)
UNSTRATIFIED_DEFAULT_WEIGHTS = (4.0, 1.0)

#: Fixed seed for the stratified validation ordering: every epoch evaluates
#: the same interleaved batch sequence, so fake-only leading batches can no
#: longer mislead logs and val metrics are reproducible. Overridable via
#: ``training.val_sampler_seed``.
VAL_SAMPLER_SEED = 42

#: FF++ forgery types for per-manipulation validation reporting.
FFPP_MANIPULATIONS = ("DF", "F2F", "FS", "NT")


def update_best(val_metrics, best_acc, best_auc):
    """AUC-keyed best-checkpoint selection.

    Under a fake-majority validation prior a majority classifier reaches high
    accuracy at AUC ~ 0.5, so accuracy must never promote a checkpoint: only
    strict AUC improvement counts as best. Accuracy/TDR stay tracked (and
    logged) as secondary metrics.
    """
    is_best = val_metrics["auc"] > best_auc
    best_auc = max(best_auc, val_metrics["auc"])
    best_acc = max(best_acc, val_metrics["acc"])
    return is_best, best_acc, best_auc


def is_stratified_sampler(cfg):
    """Whether the training entrypoint builds stratified 50/50 batches."""
    training = cfg.get("training", None) or {}
    return training.get("sampler", STRATIFIED_SAMPLER) == STRATIFIED_SAMPLER


def apply_class_weight_defaults(loss_configs, stratified=True):
    """Fill omitted real_weight/fake_weight on ce/focal entries in place.

    Entries that already set the keys (YAML or CLI override) are left
    untouched — explicit config always wins over the sampler default.
    """
    default_real, default_fake = (
        STRATIFIED_DEFAULT_WEIGHTS if stratified else UNSTRATIFIED_DEFAULT_WEIGHTS
    )
    for entry in loss_configs:
        if entry.get("name") not in CLASSIFICATION_LOSS_NAMES:
            continue
        if "real_weight" not in entry:
            entry["real_weight"] = default_real
        if "fake_weight" not in entry:
            entry["fake_weight"] = default_fake


def _build_backbone(cfg):
    backbone_cfg = cfg.backbone
    kwargs = {}
    if backbone_cfg.name == "xception":
        kwargs["separate_stream_bn"] = bool(
            backbone_cfg.get("separate_stream_bn", False)
        )
    return BACKBONES.get(backbone_cfg.name)(
        fc_in_features=backbone_cfg.fc_in_features,
        num_classes=2,
        pretrained=backbone_cfg.get("pretrained", True),
        **kwargs,
    )


def _build_fusion(cfg):
    fusion_cfg = cfg.fusion
    if fusion_cfg.name == "mpsm":
        return FUSIONS.get("mpsm")(k=fusion_cfg.get("patch_size", 5))
    return FUSIONS.get(fusion_cfg.name)()


def _build_detector(cfg, backbone, fusion):
    # Attention width: paper-faithful preserved width by default
    # (bottleneck_ratio=1, i.e. conv1 2C->C with no squeeze). Values >1 enable
    # the bottleneck ablation and are logged below.
    attn_cfg = cfg.get("attention", {}) or {}
    try:
        bottleneck_ratio = int(attn_cfg.get("bottleneck_ratio", 1))
    except Exception:
        bottleneck_ratio = 1
    if bottleneck_ratio is None or bottleneck_ratio < 1:
        bottleneck_ratio = 1
    frequency_stem = None
    freq_cfg = cfg.get("frequency", {}) or {}
    if freq_cfg.get("filter_bank", False):
        from models.frequency_stem import FrequencyFilterBank
        frequency_stem = FrequencyFilterBank(
            learnable=bool(freq_cfg.get("filter_bank_learnable", True))
        )
    return Detector(
        backbone=backbone,
        fusion=fusion,
        mode=cfg.training_mode,
        num_classes=2,
        attention_bottleneck_ratio=bottleneck_ratio,
        frequency_stem=frequency_stem,
    )


def _build_transforms(cfg):
    aug_cfg = cfg.augmentation
    transform = get_augmentation(name=aug_cfg.name, include_normalize=False)
    norm_name = aug_cfg.get("norm", "imagenet")
    normalize = get_normalize(norm=norm_name)
    # Independent frequency-stream normalization; defaults to the RGB norm so
    # old configs behave exactly as before.
    freq_normalize = get_normalize(norm=aug_cfg.get("freq_norm", norm_name))
    if aug_cfg.get("two_transform", False):
        transform = TwoTransform(transform)
    rgb_only = bool(cfg.get("rgb_only", False))
    return transform, normalize, freq_normalize, rgb_only


def _frequency_config(cfg):
    return cfg.get("frequency", {}) or {}


def _build_frequency(cfg, transform, rgb_only=False):
    """Build the frequency cue and its normalization.

    Legacy configs (no ``frequency`` section) keep the ImageNet-normalized
    [0, 1] cue.  The Phase B config sets ``frequency.signed`` and
    ``frequency.standardize``; the latter uses cached train-split statistics
    and auto-estimates them once when the cache is missing.
    """
    if rgb_only:
        return None, None
    freq_cfg = _frequency_config(cfg)
    cue = FrequencyCue(
        alpha=float(freq_cfg.get("alpha", 0.33)),
        mode=freq_cfg.get("mode", "highpass"),
        signed=bool(freq_cfg.get("signed", False)),
        signed_clip=float(freq_cfg.get("signed_clip", 3.0)),
    )
    if not freq_cfg.get("standardize", False):
        norm_name = cfg.augmentation.get("freq_norm", cfg.augmentation.get("norm", "imagenet"))
        return cue, get_normalize(norm=norm_name)

    explicit_mean = freq_cfg.get("mean", None)
    explicit_std = freq_cfg.get("std", None)
    stats = None
    if explicit_mean is not None and explicit_std is not None:
        from frequency.stats import _as_channel_stats
        mean, std = _as_channel_stats(explicit_mean, explicit_std)
        stats = {"mean": mean, "std": std, "source": "config"}
    else:
        from frequency.stats import DEFAULT_STATS_PATH, load_frequency_stats
        stats_path = freq_cfg.get("stats_path", DEFAULT_STATS_PATH)
        stats = load_frequency_stats(stats_path)
        if stats is None:
            from frequency.stats import compute_frequency_stats, save_frequency_stats
            print(
                f"[frequency] no cached stats at {stats_path}; estimating from "
                "the training split (one-off)."
            )
            probe = _build_dataset(
                cfg,
                transform,
                None,
                cue,
                freq_normalize=None,
                rgb_only=False,
                split="train",
                exclude_manipulation=cfg.dataset.get("holdout_manipulation"),
                balance=False,
            )
            mean, std, count = compute_frequency_stats(
                probe,
                num_samples=int(freq_cfg.get("stats_samples", 2048)),
                seed=int(freq_cfg.get("stats_seed", 42)),
            )
            save_frequency_stats(stats_path, mean, std, count)
            stats = {"mean": mean, "std": std, "count": count, "source": stats_path}
            print(f"[frequency] wrote {stats_path}: mean={mean} std={std}")

    import torchvision.transforms as transforms
    freq_normalize = transforms.Normalize(mean=stats["mean"], std=stats["std"])
    return cue, freq_normalize


def _build_dataset(
    cfg,
    transform,
    normalize,
    freq_cue,
    freq_normalize=None,
    rgb_only=False,
    split="train",
    manipulation=None,
    exclude_manipulation=None,
    split_json=None,
    balance=True,
    return_paths=False,
    return_similarity=False,
    similarity_patch_size=5,
):
    dataset_cfg = cfg.dataset
    mode = cfg.training_mode
    if split_json is None:
        if split == "train":
            split_json = dataset_cfg.split_json
        else:
            split_json = dataset_cfg.get("val_split_json", dataset_cfg.split_json)
    balance_cfg = dataset_cfg.get("balance")
    balance_aug = None
    if balance_cfg and split == "train" and balance:
        balance_aug = get_balance_augmentation()
    dataset = FFppDataset(
        root=dataset_cfg.root,
        split_json=split_json,
        transform=transform,
        freq_cue=None if rgb_only else freq_cue,
        normalize=normalize,
        freq_normalize=freq_normalize,
        rgb_only=rgb_only,
        mode=mode,
        quality=dataset_cfg.get("quality", "c23"),
        manipulation=manipulation or dataset_cfg.get("manipulation", "all"),
        split=split,
        balance=balance_cfg if split == "train" and balance else None,
        balance_aug=balance_aug,
        exclude_manipulation=exclude_manipulation,
        return_paths=return_paths,
        return_similarity=return_similarity,
        similarity_patch_size=similarity_patch_size,
    )
    return dataset


def _optimizer_cfg(cfg):
    try:
        return cfg.get("optimizer", {}) or {}
    except AttributeError:
        return cfg["optimizer"]


def _build_optimizer(model, cfg):
    opt_cfg = _optimizer_cfg(cfg)
    base_lr = float(opt_cfg.get("lr", 0.001))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0001))
    head_lr_mult = float(opt_cfg.get("head_lr_mult", 1.0) or 1.0)
    backbone = getattr(model, "backbone", None)
    # Default head_lr_mult=1.0 keeps the legacy single param group exactly
    # (checkpoint-compatible: optimizer state dicts keep one group). Only a
    # non-1.0 multiplier splits pretrained backbone vs random head/attention.
    if head_lr_mult == 1.0 or backbone is None:
        return torch.optim.Adam(
            model.parameters(),
            lr=base_lr,
            weight_decay=weight_decay,
        )
    backbone_ids = {id(p) for p in backbone.parameters()}
    backbone_params = list(backbone.parameters())
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    if not head_params:
        return torch.optim.Adam(
            model.parameters(),
            lr=base_lr,
            weight_decay=weight_decay,
        )
    print(
        f"[us17] param groups: backbone lr={base_lr} "
        f"({len(backbone_params)} tensors) vs "
        f"head/attention lr={base_lr * head_lr_mult} "
        f"({len(head_params)} tensors, mult={head_lr_mult})"
    )
    return torch.optim.Adam(
        [
            {"params": backbone_params, "lr": base_lr,
             "weight_decay": weight_decay, "name": "backbone"},
            {"params": head_params, "lr": base_lr * head_lr_mult,
             "weight_decay": weight_decay, "name": "head"},
        ]
    )


def _warmup_epochs(cfg):
    try:
        return int(_optimizer_cfg(cfg).get("warmup_epochs", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _apply_linear_warmup(optimizer, base_lrs, epoch, warmup_epochs):
    """Linearly ramp each param group from base/warmup to base.

    Called at the start of every epoch; a no-op once ``epoch`` reaches
    ``warmup_epochs`` (or when warmup is 0 = legacy). Absolute-epoch based,
    so a resumed run never replays warmup. The StepLR below derives each
    step from its own base LRs and only takes over after warmup (we
    re-apply the ramp every warming epoch, overwriting its post-step value).
    Returns True while warming.
    """
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return False
    scale = (epoch + 1) / warmup_epochs
    for group, base in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base * scale
    return True


def _build_scheduler(optimizer, cfg, start_epoch=0):
    """Legacy StepLR(10, 0.5); linear warmup (if any) is applied per-epoch.

    ``optimizer.warmup_epochs=0`` (default) = current behavior, untouched.
    When >0, :func:`_apply_linear_warmup` ramps each group (backbone base LR
    and scaled head LR alike) over the first warmup_epochs epochs; the
    StepLR keeps stepping every epoch as before. ``start_epoch`` is kept for
    callers; scheduler state is now restored from the checkpoint (see
    :func:`_restore_legacy_lr` for checkpoints written before that).
    """
    _ = (cfg, start_epoch)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)


def _restore_legacy_lr(optimizer, base_lrs, scheduler, start_epoch,
                       step_size=10, gamma=0.5):
    """Reconstruct the absolute StepLR state for pre-fix checkpoints.

    Old checkpoints store the optimizer LR from *before* the end-of-epoch
    scheduler step and have no scheduler state. On resume the next epoch must
    use the LR the uninterrupted run would have used, and later decays must
    still land on absolute epoch multiples of ``step_size``.
    """
    scale = gamma ** (start_epoch // step_size)
    for group, base in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base * scale
    scheduler.last_epoch = start_epoch


def _build_losses(cfg, stratified=True):
    loss_configs = list(cfg.loss)
    apply_class_weight_defaults(loss_configs, stratified=stratified)
    return LossComposite(loss_configs)


def _build_train_loader(train_dataset, train_labels, cfg):
    training_cfg = cfg.training
    if is_stratified_sampler(cfg):
        train_sampler = StratifiedBatchSampler(train_labels, batch_size=training_cfg.batch_size)
        return DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=training_cfg.get("num_workers", 0),
        )
    return DataLoader(
        train_dataset,
        batch_size=training_cfg.batch_size,
        shuffle=True,
        num_workers=training_cfg.get("num_workers", 0),
    )


def _build_val_loader(val_dataset, cfg):
    """Stratified validation loader with fixed-seed ordering.

    The FF++ val split is fake-majority and stored fakes-first, so sequential
    iteration leads with fake-only batches. Stratified batches interleave the
    classes; the fixed seed makes the order identical every epoch.
    ``drop_last=False`` keeps full coverage (no val sample is skipped).
    """
    training_cfg = cfg.training
    val_labels = [int(label) for _, label in val_dataset.imgs]
    seed = training_cfg.get("val_sampler_seed", VAL_SAMPLER_SEED)
    val_sampler = StratifiedBatchSampler(
        val_labels,
        batch_size=training_cfg.batch_size,
        drop_last=False,
        seed=seed,
    )
    return DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=training_cfg.get("num_workers", 0),
    )


def _softmax_np(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def score_loader(model, loader, device, training_mode):
    """Score every sample of a loader; return (labels, P(fake)) arrays."""
    was_training = model.training
    model.eval()
    all_labels = []
    all_scores = []
    with torch.no_grad():
        for batch in loader:
            rgb = batch[0].to(device)
            freq = batch[1].to(device)
            if training_mode == "rfam_core":
                model_out = model(rgb, freq, doubled=False)
            else:
                model_out = model(rgb, freq)
            logits = model_out["logits"].detach().cpu().numpy()
            labels = batch[2]
            if torch.is_tensor(labels):
                labels = labels.detach().cpu().numpy()
            else:
                labels = np.asarray(labels, dtype=np.float64)
            all_labels.append(np.asarray(labels, dtype=np.float64).ravel())
            all_scores.append(_softmax_np(np.asarray(logits, dtype=np.float64))[:, 1])
    if was_training:
        model.train()
    return np.concatenate(all_labels), np.concatenate(all_scores)


def detection_metrics(labels, scores):
    """Flat accuracy/AUC/TDR/per-class-gap metrics for scored eval outputs."""
    metrics = {
        "acc": compute_accuracy(np.asarray(scores), np.asarray(labels)),
        "auc": compute_auc(np.asarray(scores), np.asarray(labels)),
    }
    for thr, val in compute_tdr(np.asarray(scores), np.asarray(labels)).items():
        metrics[f"tdr_{thr}"] = val
    metrics.update(compute_fake_prob_gap(np.asarray(scores), np.asarray(labels)))
    return metrics


def evaluate_per_manipulation(model, loaders, device, training_mode):
    """Score one loader per FF++ manipulation; return {manip: metrics}."""
    results = {}
    for manip, loader in loaders.items():
        labels, scores = score_loader(model, loader, device, training_mode)
        results[manip] = detection_metrics(labels, scores)
    return results


def evaluate_holdout(model, loader, device, training_mode):
    """Frame/video metrics on the LOMO hold-out (reported, never selected)."""
    from evaluation.harness import evaluate_predictions, score_loader_with_paths

    paths, labels, scores = score_loader_with_paths(model, loader, device, training_mode)
    report = evaluate_predictions(paths, labels, scores, n_bootstrap=0)
    return report


def validate_ema(trainer, model, ema, epoch):
    """Validate the EMA weights, then restore the raw training weights.

    The raw state is staged on CPU so the GPU peak does not grow by two full
    model copies.  Cost is one host<->device copy per epoch.
    """
    device = next(model.parameters()).device
    raw_state = {
        key: value.detach().to("cpu", copy=True)
        for key, value in model.state_dict().items()
    }
    ema.copy_to(model)
    metrics = trainer.validate(epoch)
    model.load_state_dict({key: value.to(device) for key, value in raw_state.items()})
    del raw_state
    return metrics


def _setup_mlflow(cfg):
    if not _MLFLOW_AVAILABLE:
        return
    mlflow_cfg = cfg.get("mlflow", {})
    experiment_name = mlflow_cfg.get("experiment_name", "default")
    mlflow.set_experiment(experiment_name)
    mlflow.start_run()
    mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))


def _log_metrics(metrics, epoch):
    if not _MLFLOW_AVAILABLE:
        return
    mlflow.log_metrics(metrics, step=epoch)


def _log_checkpoint(path):
    if not _MLFLOW_AVAILABLE:
        return
    mlflow.log_artifact(path, artifact_path="checkpoints")


def _get_trainer_cls(training_mode):
    if training_mode == "rfam":
        return RFAMTrainer
    if training_mode == "rfam_core":
        return RFAMxCORETrainer
    raise ValueError(f"Unknown training_mode: {training_mode}")


def _build_mflow_log_fn():
    if not _MLFLOW_AVAILABLE:
        return None
    return lambda metrics, step: mlflow.log_metrics(metrics, step=step)


def _log_issue6_options(cfg, model):
    """Log issue #6 ablation knobs so thesis runs are defensible."""
    training = cfg.get("training", {}) or {}
    attn = cfg.get("attention", {}) or {}
    bottleneck = getattr(model, "attention_bottleneck_ratio", 1)
    if bottleneck is None:
        bottleneck = int(attn.get("bottleneck_ratio", 1) or 1)
    accum = training.get("accum_steps", 1)
    freeze = training.get("freeze_early_bn_blocks", 0)
    batch_size = training.get("batch_size", "?")
    try:
        effective = int(batch_size) * int(accum) if batch_size != "?" else "?"
    except Exception:
        effective = "?"
    levels = None
    try:
        for entry in cfg.get("loss", []) or []:
            if str(entry.get("name", "")).startswith("consistency_"):
                levels = entry.get("levels", "high (default)")
                break
    except Exception:
        pass
    print(
        f"[issue#6] consistency levels={levels}, "
        f"attention bottleneck_ratio={bottleneck} "
        f"({'preserved width (paper)' if int(bottleneck or 1) == 1 else 'BOTTLENECK ablation'}), "
        f"effective batch={effective} (batch_size={batch_size} x accum_steps={accum}), "
        f"freeze_early_bn_blocks={freeze}"
    )


def train(cfg, resume=None):
    # Fail fast on triple balancing even for programmatic callers that bypass
    # load_config (the CLI path already validates; this is idempotent there).
    validate_config(cfg)
    stratified = is_stratified_sampler(cfg)
    seed = seed_everything(cfg.training.get("seed", None))
    if seed is not None:
        print(f"[seed] global seed={seed}")

    _setup_mlflow(cfg)

    saved_config = OmegaConf.to_container(cfg, resolve=True)
    training_cfg = cfg.training
    checkpoint_dir = training_cfg.get("checkpoint_dir", "checkpoints")
    save_interval = training_cfg.get("save_interval", 5)
    os.makedirs(checkpoint_dir, exist_ok=True)

    log_interval = training_cfg.get("log_interval", 50)
    mlflow_log_fn = _build_mflow_log_fn()

    transform, normalize, _legacy_freq_norm, rgb_only = _build_transforms(cfg)
    freq_cue, freq_normalize = _build_frequency(cfg, transform, rgb_only=rgb_only)
    holdout = cfg.dataset.get("holdout_manipulation", None)
    fusion_cfg = cfg.get("fusion", {}) or {}
    use_similarity = (
        fusion_cfg.get("name", "concat") == "mpsm"
        and cfg.training_mode == "rfam_core"
    )
    similarity_patch_size = int(fusion_cfg.get("patch_size", 5) or 5)

    train_dataset = _build_dataset(
        cfg,
        transform,
        normalize,
        freq_cue,
        freq_normalize=freq_normalize,
        rgb_only=rgb_only,
        split="train",
        exclude_manipulation=holdout,
        return_similarity=use_similarity,
        similarity_patch_size=similarity_patch_size,
    )
    train_labels = [int(label) for _, label in train_dataset.imgs]
    train_loader = _build_train_loader(train_dataset, train_labels, cfg)

    test_augs = get_augmentation(name="None", include_normalize=False)
    val_dataset = _build_dataset(
        cfg,
        test_augs,
        normalize,
        freq_cue,
        freq_normalize=freq_normalize,
        rgb_only=rgb_only,
        split="test",
        exclude_manipulation=holdout,
        return_similarity=use_similarity,
        similarity_patch_size=similarity_patch_size,
    )
    val_loader = _build_val_loader(val_dataset, cfg)

    holdout_loader = None
    if holdout:
        holdout_split_json = cfg.dataset.get("holdout_split_json", None)
        if not holdout_split_json:
            val_json = cfg.dataset.get("val_split_json", cfg.dataset.split_json)
            candidate = os.path.join(os.path.dirname(val_json), "test.json")
            holdout_split_json = candidate if os.path.isfile(candidate) else val_json
        holdout_dataset = _build_dataset(
            cfg,
            test_augs,
            normalize,
            freq_cue,
            freq_normalize=freq_normalize,
            rgb_only=rgb_only,
            split="test",
            manipulation=holdout,
            split_json=holdout_split_json,
            balance=False,
            return_paths=True,
        )
        holdout_loader = DataLoader(
            holdout_dataset,
            batch_size=training_cfg.batch_size,
            shuffle=False,
            num_workers=training_cfg.get("num_workers", 0),
            drop_last=False,
        )
        print(
            f"[lomo] hold-out={holdout}: {len(holdout_dataset)} eval frames "
            f"from {holdout_split_json}; train/val exclude it."
        )

    # Per-manipulation validation reporting (FF++ dataset path only): one
    # loader per forgery type over the same val split, scored with the
    # in-memory model after each epoch.
    holdout_types = set(resolve_manipulations(holdout)) if holdout else set()
    per_manip_loaders = {}
    if cfg.dataset.get("name", "") == "ffpp":
        for manip in FFPP_MANIPULATIONS:
            # holdout_types holds canonical names ("Deepfakes"), while the
            # reporting loop uses short aliases ("DF"); resolve before skipping
            # so the LOMO fold never leaks into per-manipulation validation.
            if set(resolve_manipulations(manip)) & holdout_types:
                continue
            manip_dataset = _build_dataset(
                cfg,
                test_augs,
                normalize,
                freq_cue,
                freq_normalize=freq_normalize,
                rgb_only=rgb_only,
                split="test",
                manipulation=manip,
            )
            if len(manip_dataset) == 0:
                continue
            per_manip_loaders[manip] = DataLoader(
                manip_dataset,
                batch_size=training_cfg.batch_size,
                shuffle=False,
                num_workers=training_cfg.get("num_workers", 0),
                drop_last=False,
            )

    backbone = _build_backbone(cfg)
    fusion = _build_fusion(cfg)
    model = _build_detector(cfg, backbone, fusion)

    _log_issue6_options(cfg, model)

    optimizer = _build_optimizer(model, cfg)
    # Configured base LRs per group, captured before resume overwrites them;
    # the linear warmup ramp keys off these, never off restored state.
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    warmup_epochs = _warmup_epochs(cfg)
    loss_composite = _build_losses(cfg, stratified=stratified)

    start_epoch = 0
    best_acc = 0.0
    best_auc = 0.0
    best_epoch = -1

    if resume is not None:
        print(f"Resuming from checkpoint: {resume}")
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt.get("acc", 0.0)
        best_auc = ckpt.get("auc", 0.0)
        best_epoch = ckpt.get("epoch", -1)
        print(
            f"  Resumed from epoch {start_epoch}, best_acc={best_acc:.4f}, best_auc={best_auc:.4f}"
        )
        if "val_acc" in ckpt and "val_auc" in ckpt:
            print(
                f"  Checkpoint epoch metrics: val_acc={ckpt['val_acc']:.4f}, "
                f"val_auc={ckpt['val_auc']:.4f}"
            )

    trainer_cls = _get_trainer_cls(cfg.training_mode)
    trainer = trainer_cls(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_composite=loss_composite,
        config=OmegaConf.to_container(cfg, resolve=True),
        log_interval=log_interval,
        mlflow_log_fn=mlflow_log_fn,
    )

    ema_decay = float(training_cfg.get("ema_decay", 0) or 0)
    ema = None
    if ema_decay > 0:
        ema = ModelEMA(model, decay=ema_decay)
        trainer.ema = ema
        print(f"[ema] enabled: decay={ema_decay} (weights kept on {trainer.device})")

    if resume is not None:
        # ``torch.load(..., map_location="cpu")`` restores the optimizer state
        # on CPU, while the trainer moves the model (and its gradients) to the
        # target device. Relocate the restored state before the first step so
        # Adam never sees CUDA gradients with CPU exp_avg/exp_avg_sq tensors.
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(trainer.device)

        # Keep MLflow's step axis aligned with the uninterrupted run. Legacy
        # checkpoints have no global_step; the epoch boundary is a safe
        # reconstruction (global_step increments once per training batch).
        trainer.global_step = ckpt.get(
            "global_step", start_epoch * len(train_loader)
        )
        if ckpt.get("scaler") is not None and trainer.scaler is not None:
            trainer.scaler.load_state_dict(ckpt["scaler"])
        if ema is not None:
            if "ema" in ckpt:
                ema.load_state_dict(ckpt["ema"])
                ema.updates = int(ckpt.get("ema_updates", ema.updates))
                print(f"  Restored EMA (updates={ema.updates})")
            else:
                print("  WARNING: EMA enabled but checkpoint has no EMA weights; starting fresh")

    lr_scheduler = _build_scheduler(optimizer, cfg, start_epoch=start_epoch)

    if resume is not None:
        if "lr_scheduler" in ckpt:
            # New checkpoints are written after the end-of-epoch scheduler
            # step, so this state already describes the resumed epoch.
            lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        else:
            # Pre-fix checkpoints: rebuild the absolute StepLR phase and LR.
            _restore_legacy_lr(
                optimizer, base_lrs, lr_scheduler, start_epoch
            )
        print(f"  Resumed LR: {[g['lr'] for g in optimizer.param_groups]}")

    early_stopping = EarlyStopping(patience=training_cfg.get("patience", 5), mode="max")

    total_epochs = training_cfg.epochs
    device = next(model.parameters()).device
    selection_metric = training_cfg.get("selection_metric", "val_auc")
    freq_stats = None
    if cfg.get("frequency", {}).get("standardize", False) and freq_normalize is not None:
        # torchvision stores Normalize.mean/std as plain lists; accept both
        # lists and tensors so this survives a torchvision version change.
        freq_stats = {
            "mean": [float(v) for v in freq_normalize.mean],
            "std": [float(v) for v in freq_normalize.std],
        }

    for epoch in range(start_epoch, total_epochs):
        _apply_linear_warmup(optimizer, base_lrs, epoch, warmup_epochs)
        train_metrics = trainer.train_epoch(epoch)
        val_metrics = trainer.validate(epoch)
        ema_metrics = None
        if ema is not None:
            ema_metrics = validate_ema(trainer, model, ema, epoch)
        select_metrics = val_metrics
        if selection_metric == "val_ema_auc" and ema_metrics is not None:
            select_metrics = ema_metrics
        val_acc = select_metrics["acc"]
        val_auc = select_metrics["auc"]

        step = trainer.global_step
        if _MLFLOW_AVAILABLE:
            mlflow.log_metrics({f"train/{k}": v for k, v in train_metrics.items()}, step=step)
            mlflow.log_metrics({f"val/{k}": v for k, v in val_metrics.items()}, step=step)
            if ema_metrics is not None:
                mlflow.log_metrics(
                    {f"val_ema/{k}": v for k, v in ema_metrics.items()}, step=step
                )

        lomo_metrics = None
        if holdout_loader is not None:
            lomo_report = evaluate_holdout(model, holdout_loader, device, cfg.training_mode)
            lomo_metrics = {
                "frame_auc": lomo_report["frame"]["auc"],
                "frame_eer": lomo_report["frame"]["eer"],
                "video_auc": lomo_report["video"]["auc"],
                "video_eer": lomo_report["video"]["eer"],
            }
            if _MLFLOW_AVAILABLE:
                mlflow.log_metrics(
                    {f"lomo/{k}": v for k, v in lomo_metrics.items()}, step=step
                )
            print(
                f"LOMO {holdout} {epoch + 1}  |  "
                f"frame_auc={lomo_metrics['frame_auc']:.4f} "
                f"video_auc={lomo_metrics['video_auc']:.4f}"
            )

        if per_manip_loaders:
            manip_metrics = evaluate_per_manipulation(
                model, per_manip_loaders, device, cfg.training_mode
            )
            if _MLFLOW_AVAILABLE:
                flat = {
                    f"val_manip/{m}/{k}": v
                    for m, mm in manip_metrics.items()
                    for k, v in mm.items()
                }
                mlflow.log_metrics(flat, step=step)
            parts = "  ".join(
                f"{m}: auc={mm['auc']:.3f} gap={mm['gap']:.3f}" for m, mm in manip_metrics.items()
            )
            print(f"Val-manip {epoch + 1}  |  {parts}")

        print(
            f"Epoch {epoch + 1} summary  |  "
            f"select={selection_metric} val_auc={val_auc:.4f} val_acc={val_acc:.4f} "
            f"val_gap={select_metrics.get('gap', 0.0):.4f}"
        )

        # Best-checkpoint selection and early stopping key on the configured
        # AUC only; accuracy/TDR are logged above as secondary metrics.
        is_best, best_acc, best_auc = update_best(select_metrics, best_acc, best_auc)

        # Step before checkpointing: the saved optimizer LR and scheduler state
        # then describe the *next* epoch, which is what ``start_epoch`` resumes
        # into. This keeps StepLR decays on absolute epoch multiples.
        lr_scheduler.step()

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "scaler": trainer.scaler.state_dict() if trainer.scaler is not None else None,
            "global_step": trainer.global_step,
            "acc": best_acc,
            "auc": best_auc,
            "val_acc": val_acc,
            "val_auc": val_auc,
            "epoch": epoch,
            "training_mode": cfg.training_mode,
            "config": saved_config,
            "selection_metric": selection_metric,
            "freq_stats": freq_stats,
            "seed": cfg.training.get("seed", None),
        }
        if ema_metrics is not None:
            state["val_ema_acc"] = ema_metrics["acc"]
            state["val_ema_auc"] = ema_metrics["auc"]
        if lomo_metrics is not None:
            state["lomo_metrics"] = lomo_metrics

        last_path = os.path.join(checkpoint_dir, "last.pth")
        last_state = state
        if ema is not None:
            last_state = dict(state)
            last_state["ema"] = ema.state_dict()
            last_state["ema_updates"] = ema.updates
        save_checkpoint(last_state, last_path)

        if is_best:
            best_epoch = epoch
            best_name = f"best_acc_{best_acc:.3f}_auc_{best_auc:.3f}.pth"
            best_path = os.path.join(checkpoint_dir, best_name)
            save_checkpoint(state, best_path)
            _log_checkpoint(best_path)
            print(f"  New best AUC {best_auc:.4f} (acc {best_acc:.4f}) -> {best_path}")
            if ema is not None:
                ema_name = f"best_ema_acc_{best_acc:.3f}_auc_{best_auc:.3f}.pth"
                ema_path = os.path.join(checkpoint_dir, ema_name)
                ema_state = dict(state)
                ema_state["model"] = ema.state_dict()
                ema_state["ema"] = ema.state_dict()
                ema_state["ema_updates"] = ema.updates
                save_checkpoint(ema_state, ema_path)
                _log_checkpoint(ema_path)
                print(f"  EMA weights -> {ema_path}")

        if (epoch + 1) % save_interval == 0:
            periodic_name = f"epoch_{epoch}_acc_{val_acc:.3f}_auc_{val_auc:.3f}.pth"
            periodic_path = os.path.join(checkpoint_dir, periodic_name)
            save_checkpoint(state, periodic_path)
            _log_checkpoint(periodic_path)

        early_stopping(val_auc)
        if early_stopping.should_stop:
            print(f"\nEarly stopping triggered after epoch {epoch + 1}")
            break

    if _MLFLOW_AVAILABLE:
        mlflow.log_metrics(
            {
                "best/acc": best_acc,
                "best/auc": best_auc,
                "best/epoch": float(best_epoch),
            }
        )


def main():
    parser = argparse.ArgumentParser(description="RFAM / RFAMxCORE Training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotlist overrides, e.g. training.lr=0.0001",
    )
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
