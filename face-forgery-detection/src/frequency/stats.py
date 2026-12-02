"""Frequency-stream standardization statistics.

The frequency cue is a sparse, signed residual; ImageNet mean/std (designed
for RGB pixels) crushes it to an almost constant input.  These helpers
estimate per-channel mean/std over the *training* split and cache them so the
same transform is used at evaluation time.

Usage::

    PYTHONPATH=src python -m frequency.stats --config configs/rfam_core_lomo.yaml

The script writes ``frequency.stats_path`` from the config (default:
``configs/frequency_stats.json``).  Training also auto-estimates and caches
the file when it is missing, but running it once explicitly makes the run
reproducible and keeps the first epoch fast.
"""

import argparse
import json
import os

import numpy as np
import torch
from omegaconf import OmegaConf

DEFAULT_STATS_PATH = "configs/frequency_stats.json"


def _as_channel_stats(mean, std):
    mean = [float(v) for v in (mean or [0.0, 0.0, 0.0])]
    std = [float(v) for v in (std or [1.0, 1.0, 1.0])]
    if len(mean) == 1:
        mean = mean * 3
    if len(std) == 1:
        std = std * 3
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("frequency mean/std must have 1 or 3 values")
    return mean, [max(v, 1e-6) for v in std]


def load_frequency_stats(path):
    """Load cached stats, returning ``None`` when the file is absent."""
    if not path or not os.path.isfile(path):
        return None
    with open(path) as f:
        data = json.load(f)
    mean, std = _as_channel_stats(data.get("mean"), data.get("std"))
    return {
        "mean": mean,
        "std": std,
        "count": int(data.get("count", 0)),
        "source": path,
    }


def save_frequency_stats(path, mean, std, count):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "count": int(count),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def _iter_views(dataset, indices):
    for idx in indices:
        image = dataset._load_image(idx)
        view = dataset._augmented_view(image)
        views = view if isinstance(view, (list, tuple)) else [view]
        for item in views:
            if not torch.is_tensor(item):
                item = torch.as_tensor(np.asarray(item))
            yield item.float()


def compute_frequency_stats(dataset, num_samples=2048, seed=42):
    """Estimate per-channel mean/std of the raw (pre-normalization) cue.

    ``dataset`` must expose the training transform and a frequency cue; its
    normalizers are bypassed because the statistics are computed on the raw
    [0, 1] / signed residual.  Sampling is deterministic for a given seed.
    """
    if dataset.freq_cue is None:
        raise ValueError("compute_frequency_stats requires a frequency cue")
    total = len(dataset)
    if total == 0:
        raise ValueError("cannot estimate frequency stats on an empty dataset")
    num_samples = min(int(num_samples), total)
    rng = np.random.RandomState(seed)
    indices = np.sort(rng.choice(total, size=num_samples, replace=False))

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq = torch.zeros(3, dtype=torch.float64)
    count = 0
    with torch.no_grad():
        for view in _iter_views(dataset, indices):
            raw = dataset.freq_cue(view)
            if isinstance(raw, (list, tuple)):
                raw = raw[0]
            raw = raw.detach().cpu().double()
            if raw.dim() == 4:
                raw = raw[0]
            if raw.shape[0] != 3:
                raise ValueError(f"frequency cue returned {raw.shape[0]} channels, expected 3")
            channel_sum += raw.sum(dim=(1, 2))
            channel_sq += (raw * raw).sum(dim=(1, 2))
            count += raw.shape[1] * raw.shape[2]

    if count == 0:
        raise ValueError("frequency statistics collected no pixels")
    mean = (channel_sum / count).numpy()
    var = (channel_sq / count).numpy() - mean**2
    std = np.sqrt(np.maximum(var, 1e-12))
    return mean.tolist(), std.tolist(), int(count)


def main():
    parser = argparse.ArgumentParser(description="Estimate frequency-stream statistics")
    parser.add_argument("--config", required=True, help="Training YAML config")
    parser.add_argument("--output", default=None, help="Override frequency.stats_path")
    parser.add_argument("--samples", type=int, default=2048, help="Frames to sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    from datasets.ff import FFppDataset
    from frequency.dct import FrequencyCue
    from transforms.augmentations import get_augmentation

    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    freq_cfg = cfg.get("frequency", {}) or {}
    aug_cfg = cfg.get("augmentation", {}) or {}
    dataset_cfg = cfg.dataset

    output = args.output or freq_cfg.get("stats_path", DEFAULT_STATS_PATH)
    transform = get_augmentation(name=aug_cfg.get("name", "None"), include_normalize=False)
    cue = FrequencyCue(
        alpha=float(freq_cfg.get("alpha", 0.33)),
        mode=freq_cfg.get("mode", "highpass"),
        signed=bool(freq_cfg.get("signed", False)),
        signed_clip=float(freq_cfg.get("signed_clip", 3.0)),
    )
    dataset = FFppDataset(
        root=dataset_cfg.root,
        split_json=dataset_cfg.split_json,
        transform=transform,
        freq_cue=cue,
        normalize=None,
        freq_normalize=None,
        mode=cfg.training_mode,
        quality=dataset_cfg.get("quality", "c23"),
        manipulation=dataset_cfg.get("manipulation", "all"),
        exclude_manipulation=dataset_cfg.get("holdout_manipulation"),
        split="train",
        balance=None,
    )
    mean, std, count = compute_frequency_stats(dataset, num_samples=args.samples, seed=args.seed)
    save_frequency_stats(output, mean, std, count)
    print(f"wrote {output}: mean={mean} std={std} pixels={count}")


if __name__ == "__main__":
    main()
