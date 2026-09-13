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


def _validate_single_balancing_rule(cfg):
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
