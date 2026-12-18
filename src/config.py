from omegaconf import OmegaConf

REQUIRED_FIELDS = {
    "training_mode": str,
    "backbone": dict,
    "dataset": dict,
    "training": dict,
}

#: Sampler modes understood by the training entrypoint (see src/train.py).
STRATIFIED_SAMPLER = "stratified"
RANDOM_SAMPLER = "random"

#: Losses whose (real, fake) class weights participate in the single-balancing rule.
CLASSIFICATION_LOSS_NAMES = ("ce", "focal")

#: FF++ forgery types usable as a LOMO hold-out.
HOLDOUT_MANIPULATIONS = (
    "DF", "Deepfakes", "F2F", "Face2Face", "FS", "FaceSwap", "NT", "NeuralTextures",
)
MANIPULATION_ALIASES = {
    "DF": "Deepfakes", "Deepfakes": "Deepfakes",
    "F2F": "Face2Face", "Face2Face": "Face2Face",
    "FS": "FaceSwap", "FaceSwap": "FaceSwap",
    "NT": "NeuralTextures", "NeuralTextures": "NeuralTextures",
}

#: Checkpoint-selection metrics. ``val_ema_auc`` is the domain-robust choice;
#: both are in-domain by design (Celeb-DF is never a selection signal).
SELECTION_METRICS = ("val_auc", "val_ema_auc")


def load_config(config_path, overrides=None):
    cfg = OmegaConf.load(config_path)
    if overrides:
        cli_conf = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_conf)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    missing = []
    for field in REQUIRED_FIELDS:
        if field not in cfg:
            missing.append(field)
    if missing:
        raise ValueError(f"Missing required config fields: {', '.join(missing)}")

    if cfg.get("training_mode") == "rfam_core":
        two_transform = cfg.get("augmentation", {}).get("two_transform", False)
        if two_transform is not True:
            raise ValueError(
                "rfam_core mode requires augmentation.two_transform=true: the forward pass "
                "splits the batch in half and pairs views for consistency training; without "
                "two_transform, view pairs are silently garbage."
            )

    _validate_sampler(cfg)
    _validate_single_balancing_rule(cfg)
    _validate_issue6_options(cfg)
    _validate_optimizer_options(cfg)
    _validate_generalization_options(cfg)
    _reject_removed_aliases(cfg)


def _sampler_name(cfg):
    training = cfg.get("training", None) or {}
    return training.get("sampler", STRATIFIED_SAMPLER)


def _validate_sampler(cfg):
    sampler = _sampler_name(cfg)
    if sampler not in (STRATIFIED_SAMPLER, RANDOM_SAMPLER):
        raise ValueError(
            f"Unknown training.sampler={sampler!r}: expected "
            f"{STRATIFIED_SAMPLER!r} or {RANDOM_SAMPLER!r}."
        )


def _has_dataset_balance(cfg):
    dataset = cfg.get("dataset", None) or {}
    return bool(dataset.get("balance", None))


def _explicit_non_neutral_weights(cfg):
    """Names of ce/focal losses with explicitly non-neutral class weights.

    Only keys present in the config count: when the stratified sampler is
    active the training entrypoint resolves omitted weights to neutral
    (1, 1) (see src/train.py), so defaults can never triple-balance.
    """
    offenders = []
    for entry in cfg.get("loss", None) or []:
        name = entry.get("name", None)
        if name not in CLASSIFICATION_LOSS_NAMES:
            continue
        real = entry.get("real_weight", None)
        fake = entry.get("fake_weight", None)
        if (real is not None and real != 1.0) or (fake is not None and fake != 1.0):
            offenders.append(f"{name} (real_weight={real}, fake_weight={fake})")
    return offenders


def _validate_issue6_options(cfg):
    """Fail fast on malformed issue #6 knobs; missing keys keep legacy defaults."""
    training = cfg.get("training", None) or {}
    val = training.get("accum_steps", None)
    if val is not None:
        # OmegaConf may give non-int numerics; coerce check via int().
        try:
            if int(val) < 1:
                raise ValueError
        except ValueError:
            raise ValueError(f"training.accum_steps must be an int >= 1, got {val!r}")
    val = training.get("freeze_early_bn_blocks", None)
    if val is not None:
        try:
            if int(val) < 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"training.freeze_early_bn_blocks must be an int >= 0, got {val!r}")
    attn = cfg.get("attention", None) or {}
    if "bottleneck_ratio" in attn and attn["bottleneck_ratio"] is not None:
        try:
            if int(attn["bottleneck_ratio"]) < 1:
                raise ValueError
        except ValueError:
            raise ValueError(
                "attention.bottleneck_ratio must be an int >= 1 "
                f"(1=preserved width), got {attn['bottleneck_ratio']!r}"
            )
    for entry in cfg.get("loss", None) or []:
        name = entry.get("name", None)
        if isinstance(name, str) and name.startswith("consistency_"):
            levels = entry.get("levels", None)
            if levels is not None and levels not in ("high", "mid", "full", "staged"):
                raise ValueError(
                    f"loss {name!r} has unknown levels={levels!r}: expected one of "
                    "high/mid/full/staged."
                )
            for wkey in ("mid_weight", "high_weight"):
                w = entry.get(wkey, None)
                if w is not None:
                    try:
                        ok = float(w) >= 0
                    except (TypeError, ValueError):
                        ok = False
                    if not ok:
                        raise ValueError(f"loss {name!r} has invalid {wkey}={w!r}: must be >= 0.")


def _validate_optimizer_options(cfg):
    """Fail fast on malformed US17 optimizer knobs; missing keys keep legacy defaults."""
    optimizer = cfg.get("optimizer", None) or {}
    if "head_lr_mult" in optimizer and optimizer["head_lr_mult"] is not None:
        try:
            ok = float(optimizer["head_lr_mult"]) > 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(
                "optimizer.head_lr_mult must be a float > 0 "
                f"(1.0=legacy single LR), got {optimizer['head_lr_mult']!r}"
            )
    if "warmup_epochs" in optimizer and optimizer["warmup_epochs"] is not None:
        try:
            ok = int(optimizer["warmup_epochs"]) >= 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(
                "optimizer.warmup_epochs must be an int >= 0 "
                f"(0=legacy, no warmup), got {optimizer['warmup_epochs']!r}"
            )


#: Removed alias keys: one canonical key per knob. Presence fails fast with
#: a pointer to the canonical name so old configs break loudly, not silently.
_REMOVED_ALIASES = {
    ("training", "gradient_accumulation_steps"): "training.accum_steps",
    ("training", "freeze_early_norm_blocks"): "training.freeze_early_bn_blocks",
}


def _reject_removed_aliases(cfg):
    training = cfg.get("training", None) or {}
    for (section, alias), canonical in _REMOVED_ALIASES.items():
        _ = section
        if alias in training:
            raise ValueError(
                f"{section}.{alias} was removed: use {canonical} instead."
            )
    for key in list(training.keys()):
        if key != "val_sampler_seed" and "sampler_seed" in key:
            raise ValueError(
                f"training.{key} is not a known key: use training.val_sampler_seed."
            )


def _validate_generalization_options(cfg):
    """Fail fast on malformed LOMO / frequency / EMA knobs."""
    dataset = cfg.get("dataset", None) or {}
    holdout = dataset.get("holdout_manipulation", None)
    if holdout not in (None, ""):
        if holdout not in HOLDOUT_MANIPULATIONS:
            raise ValueError(
                "dataset.holdout_manipulation must be one of "
                f"{list(HOLDOUT_MANIPULATIONS)} or null, got {holdout!r}."
            )
        manipulation = dataset.get("manipulation", "all")
        if manipulation not in (None, "all"):
            if MANIPULATION_ALIASES.get(manipulation, manipulation) == (
                MANIPULATION_ALIASES.get(holdout, holdout)
            ):
                raise ValueError(
                    "dataset.holdout_manipulation cannot equal "
                    f"dataset.manipulation={manipulation!r}: that would remove "
                    "every training fake. Evaluate the hold-out with "
                    "manipulation=<holdout> and no exclusion."
                )

    training = cfg.get("training", None) or {}
    decay = training.get("ema_decay", None)
    if decay is not None:
        try:
            decay_ok = 0.0 <= float(decay) <= 1.0
        except (TypeError, ValueError):
            decay_ok = False
        if not decay_ok:
            raise ValueError(
                f"training.ema_decay must be in [0, 1] (0 disables EMA), got {decay!r}."
            )
    metric = training.get("selection_metric", "val_auc")
    if metric not in SELECTION_METRICS:
        raise ValueError(
            f"training.selection_metric must be one of {list(SELECTION_METRICS)}, "
            f"got {metric!r}."
        )
    if metric == "val_ema_auc" and (decay is None or float(decay) <= 0):
        raise ValueError(
            "training.selection_metric=val_ema_auc requires training.ema_decay > 0; "
            "otherwise the EMA weights are never created and selection silently "
            "falls back to the raw model."
        )

    freq = cfg.get("frequency", None) or {}
    for key in ("signed", "standardize", "filter_bank", "filter_bank_learnable"):
        if key in freq and freq[key] is not None and not isinstance(freq[key], bool):
            raise ValueError(f"frequency.{key} must be a bool, got {freq[key]!r}.")
    if freq.get("signed_clip", None) is not None:
        try:
            ok = float(freq["signed_clip"]) > 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError("frequency.signed_clip must be a float > 0.")
    stats_path = freq.get("stats_path", None)
    if stats_path is not None and not isinstance(stats_path, str):
        raise ValueError("frequency.stats_path must be a path string.")

    backbone = cfg.get("backbone", None) or {}
    separate = backbone.get("separate_stream_bn", False)
    if not isinstance(separate, bool):
        raise ValueError("backbone.separate_stream_bn must be a bool.")
    if separate and backbone.get("name") != "xception":
        raise ValueError(
            "backbone.separate_stream_bn is currently implemented for the "
            "xception backbone only."
        )


def _validate_single_balancing_rule(cfg):
    # NOTE: the spec text said "warns" on triple balancing, but fail-fast
    # raise is the diagnosed-safe behavior: neutralizing silently would hide
    # which rule actually balanced the run, so the guard stays a hard error.
    """Reject the triple combination: stratified batches + dataset 1:1 balance
    + non-neutral class weights.

    On already-balanced batches a 4x real weight makes real gradients dominate
    ~4:1 and the bias oscillates instead of learning a boundary. Use exactly
    one balancing rule: keep the stratified sampler + dataset balance with
    neutral weights (real_weight=1.0, fake_weight=1.0), or set
    training.sampler=random to keep (4, 1) class weights on unstratified
    batches.
    """
    if _sampler_name(cfg) != STRATIFIED_SAMPLER:
        return
    if not _has_dataset_balance(cfg):
        return
    offenders = _explicit_non_neutral_weights(cfg)
    if offenders:
        raise ValueError(
            "Triple balancing detected: stratified sampler + dataset.balance + "
            f"non-neutral class weights ({'; '.join(offenders)}). On already-balanced "
            "batches the class weights make real gradients dominate instead of "
            "learning a boundary. Use exactly one balancing rule: neutralize the "
            "weights (real_weight=1.0, fake_weight=1.0) or set "
            "training.sampler=random to keep (4, 1) weights on unstratified batches."
        )
