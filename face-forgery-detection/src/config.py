from omegaconf import OmegaConf

REQUIRED_FIELDS = {
    "training_mode": str,
    "backbone": dict,
    "dataset": dict,
    "training": dict,
}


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
