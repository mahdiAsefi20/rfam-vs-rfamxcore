#!/usr/bin/env python
"""Short AMP A/B probe: wall-clock step time and peak VRAM.

Runs N real training steps through the same builders as ``src/train.py`` (same
dataset, sampler, model, loss, trainer) once per arm, in one process so the
dataset scan is paid once.  It never validates, saves a checkpoint, or touches
MLflow.

Usage (from the repo root):

    PYTHONPATH=src python scripts/amp_probe.py \
        --config configs/rfam_core_lomo.yaml --steps 200 \
        --arms off,on --out outputs/amp_probe_phaseA.json

Each record reports seconds/step, samples/second (TwoTransform doubles the
loader batch), and peak allocated/reserved GiB.  A CUDA OOM is recorded as
``{"oom": true}`` instead of crashing the remaining arms.
"""

import argparse
import gc
import json
import os
import time

import torch
from omegaconf import OmegaConf

import models.backbones  # noqa: F401  (registry side effects)
import models.fusion  # noqa: F401
import train as T
from config import load_config
from trainer.ema import ModelEMA


class _LimitedLoader:
    """Stop after ``limit`` batches without changing the sampler."""

    def __init__(self, loader, limit):
        self._loader = loader
        self._limit = max(1, int(limit))

    def __len__(self):
        return min(len(self._loader), self._limit)

    def __iter__(self):
        for index, batch in enumerate(self._loader):
            if index >= self._limit:
                break
            yield batch


def _run_arm(cfg, train_loader, amp, steps):
    training_cfg = cfg.training
    model = T._build_detector(cfg, T._build_backbone(cfg), T._build_fusion(cfg))
    optimizer = T._build_optimizer(model, cfg)
    losses = T._build_losses(cfg, stratified=T.is_stratified_sampler(cfg))
    trainer = T._get_trainer_cls(cfg.training_mode)(
        model=model,
        train_loader=_LimitedLoader(train_loader, steps),
        val_loader=None,
        optimizer=optimizer,
        loss_composite=losses,
        config=OmegaConf.to_container(cfg, resolve=True),
        log_interval=max(1, steps // 4),
        mlflow_log_fn=None,
    )
    ema_decay = float(training_cfg.get("ema_decay", 0) or 0)
    if ema_decay > 0:
        trainer.ema = ModelEMA(model, decay=ema_decay)

    device = trainer.device
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    trainer.train_epoch(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    record = {
        "amp": amp,
        "steps": int(trainer.global_step),
        "seconds": round(elapsed, 2),
        "sec_per_step": round(elapsed / max(trainer.global_step, 1), 4),
        "two_view_samples_per_sec": round(
            trainer.global_step * int(training_cfg.batch_size) * 2 / max(elapsed, 1e-9), 1
        ),
    }
    if device.type == "cuda":
        record["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        record["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        record["device"] = torch.cuda.get_device_name(0)

    del trainer, model, optimizer, losses
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description="Short AMP A/B timing probe")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--arms", default="off,on", help="comma list of off/on")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if any(a not in ("off", "on") for a in arms):
        parser.error(f"arms must be off/on, got {arms}")

    base_cfg = load_config(args.config)
    transform, normalize, _legacy, rgb_only = T._build_transforms(base_cfg)
    freq_cue, freq_normalize = T._build_frequency(base_cfg, transform, rgb_only=rgb_only)
    holdout = base_cfg.dataset.get("holdout_manipulation", None)

    dataset = T._build_dataset(
        base_cfg,
        transform,
        normalize,
        freq_cue,
        freq_normalize=freq_normalize,
        rgb_only=rgb_only,
        split="train",
        exclude_manipulation=holdout,
    )
    labels = [int(label) for _, label in dataset.imgs]
    train_loader = T._build_train_loader(dataset, labels, base_cfg)

    print(
        f"config={args.config} frames={len(dataset)} steps/arm={args.steps} "
        f"batch={base_cfg.training.batch_size} workers={base_cfg.training.num_workers}"
    )

    records = []
    for arm in arms:
        cfg = load_config(
            args.config,
            overrides=[f"training.amp={'true' if arm == 'on' else 'false'}"],
        )
        print(f"\n== arm amp={arm}", flush=True)
        try:
            record = _run_arm(cfg, train_loader, arm, args.steps)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            record = {"amp": arm, "oom": True, "steps": 0}
        records.append(record)
        print(json.dumps(record), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(
            {
                "config": args.config,
                "steps_requested": args.steps,
                "batch_size": int(base_cfg.training.batch_size),
                "num_workers": int(base_cfg.training.num_workers),
                "amp_default": bool(base_cfg.training.get("amp", False)),
                "records": records,
            },
            handle,
            indent=2,
        )
    print(f"\nwrote {args.out}")

    off = [r["sec_per_step"] for r in records if r.get("amp") == "off" and not r.get("oom")]
    on = [r for r in records if r.get("amp") == "on" and not r.get("oom")]
    if off and on:
        baseline = sum(off) / len(off)
        print(
            f"mean off={baseline:.4f} s/step  on={on[0]['sec_per_step']:.4f} s/step  "
            f"speedup={baseline / on[0]['sec_per_step']:.2f}x"
        )


if __name__ == "__main__":
    main()
