import argparse
import warnings

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from config import load_config
from frequency.dct import FrequencyCue
from losses.composite import LossComposite
from models.detector import Detector
from registry import BACKBONES, DATASETS, FUSIONS
from trainer.rfam_core_trainer import RFAMxCORETrainer
from transforms.augmentations import get_augmentation, get_normalize
from transforms.two_transform import TwoTransform


def build_model(cfg):
    backbone_cfg = dict(cfg.backbone)
    backbone_name = backbone_cfg.pop("name")
    backbone_cls = BACKBONES.get(backbone_name)
    backbone = backbone_cls(**backbone_cfg)

    fusion_cfg = dict(cfg.fusion)
    fusion_name = fusion_cfg.pop("name")
    fusion_cls = FUSIONS.get(fusion_name)
    fusion = fusion_cls(**fusion_cfg)

    model = Detector(
        backbone=backbone,
        fusion=fusion,
        mode=cfg.training_mode,
        num_classes=2,
    )
    return model


def build_datasets(cfg):
    freq_cue = FrequencyCue()
    aug_cfg = cfg.get("augmentation", {})
    aug_name = aug_cfg.get("name", "None")
    image_size = 299
    train_transform = get_augmentation(aug_name, image_size=image_size, include_normalize=False)
    val_transform = get_augmentation("None", image_size=image_size, include_normalize=False)
    normalize = get_normalize(norm=aug_cfg.get("norm", "imagenet"))

    if aug_cfg.get("two_transform", False):
        train_transform = TwoTransform(train_transform)

    dataset_cfg = dict(cfg.dataset)
    dataset_name = dataset_cfg.pop("name")
    ds_cls = DATASETS.get(dataset_name)

    train_dataset = ds_cls(
        **dataset_cfg,
        transform=train_transform,
        freq_cue=freq_cue,
        normalize=normalize,
        mode=cfg.training_mode,
    )

    val_dataset = ds_cls(
        **dataset_cfg,
        transform=val_transform,
        freq_cue=freq_cue,
        normalize=normalize,
        mode=cfg.training_mode,
    )

    return train_dataset, val_dataset


def main():
    warnings.warn(
        "This script is deprecated. Use 'python -m src.train --config <yaml>' instead, "
        "which supports checkpoint saving, resumption, and validation.",
        DeprecationWarning,
        stacklevel=2,
    )
    parser = argparse.ArgumentParser(description="RFAMxCORE Training (deprecated)")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument(
        "overrides", nargs="*", help="Config overrides (e.g. training.lr=0.0001)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    print(OmegaConf.to_yaml(cfg))

    model = build_model(cfg)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: {model.__class__.__name__} ({param_count:,} params)")

    train_dataset, val_dataset = build_datasets(cfg)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4,
    )

    loss_composite = LossComposite(cfg.loss)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.optimizer.lr,
        weight_decay=cfg.optimizer.weight_decay,
    )

    trainer = RFAMxCORETrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_composite=loss_composite,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    mlflow_available = False
    try:
        import mlflow  # noqa: F401
        mlflow_available = True
    except ImportError:
        pass

    if mlflow_available:
        import mlflow
        mlflow.set_experiment(cfg.mlflow.experiment_name)
        with mlflow.start_run():
            mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))
            for epoch in range(cfg.training.epochs):
                train_metrics = trainer.train_epoch(epoch)
                val_metrics = trainer.validate(epoch)
                mlflow.log_metrics(
                    {f"train/{k}": v for k, v in train_metrics.items()}, step=epoch
                )
                mlflow.log_metrics(
                    {f"val/{k}": v for k, v in val_metrics.items()}, step=epoch
                )
                tl = train_metrics['loss']
                vl = val_metrics['loss']
                print(f"Epoch {epoch}: train_loss={tl:.4f}, val_loss={vl:.4f}")
    else:
        for epoch in range(cfg.training.epochs):
            train_metrics = trainer.train_epoch(epoch)
            val_metrics = trainer.validate(epoch)
            tl = train_metrics['loss']
            vl = val_metrics['loss']
            print(f"Epoch {epoch}: train_loss={tl:.4f}, val_loss={vl:.4f}")


if __name__ == "__main__":
    main()
