"""Multi-benchmark evaluation CLI (roadmap opportunity #1).

Reports frame- and video-level AUC/EER/TPR with cluster-bootstrap CIs for:

* ``ffpp_val``: the in-domain FF++ validation split (LOMO hold-out removed);
* ``lomo_holdout``: the held-out FF++ manipulation on the test split;
* ``celebdf_test``: Celeb-DF v2 test split, read as a final external test.

Protocol: Celeb-DF is a reporting-only benchmark.  Never use its scores to
select checkpoints, tune thresholds, or choose between runs.
"""

import argparse
import os

import torch

from evaluation.harness import evaluate_dataset, save_report
from frequency.dct import FrequencyCue
from inference import Inferencer
from transforms.augmentations import get_augmentation, get_normalize


def _frequency_from_config(config, checkpoint):
    freq_cfg = config.get("frequency", {}) or {}
    aug_cfg = config.get("augmentation", {}) or {}
    cue = FrequencyCue(
        alpha=float(freq_cfg.get("alpha", 0.33)),
        mode=freq_cfg.get("mode", "highpass"),
        signed=bool(freq_cfg.get("signed", False)),
        signed_clip=float(freq_cfg.get("signed_clip", 3.0)),
    )
    if not freq_cfg.get("standardize", False):
        return cue, get_normalize(norm=aug_cfg.get("freq_norm", aug_cfg.get("norm", "imagenet")))

    stats = checkpoint.get("freq_stats", None)
    if stats is None and freq_cfg.get("mean") is not None and freq_cfg.get("std") is not None:
        stats = {"mean": freq_cfg["mean"], "std": freq_cfg["std"]}
    if stats is None:
        from frequency.stats import DEFAULT_STATS_PATH, load_frequency_stats
        stats = load_frequency_stats(freq_cfg.get("stats_path", DEFAULT_STATS_PATH))
    if stats is None:
        raise FileNotFoundError(
            "frequency.standardize=true but no stats in the checkpoint/config "
            "and no stats file found. Run `python -m frequency.stats --config ...`."
        )
    import torchvision.transforms as transforms
    return cue, transforms.Normalize(mean=stats["mean"], std=stats["std"])


def build_eval_context(checkpoint_path, device, use_ema=False):
    inferencer = Inferencer(checkpoint_path, device=device, use_ema=use_ema)
    config = inferencer.config or {}
    aug_cfg = config.get("augmentation", {}) or {}
    transform = get_augmentation(name="None", include_normalize=False)
    normalize = get_normalize(norm=aug_cfg.get("norm", "imagenet"))
    rgb_only = bool(config.get("rgb_only", False))
    if rgb_only:
        cue, freq_normalize = None, None
    else:
        cue, freq_normalize = _frequency_from_config(config, inferencer.checkpoint)
    return inferencer, config, transform, normalize, cue, freq_normalize


def _ffpp_dataset(config, transform, normalize, cue, freq_normalize,
                  root, split_json, manipulation, exclude):
    from datasets.ff import FFppDataset

    return FFppDataset(
        root=root,
        split_json=split_json,
        transform=transform,
        freq_cue=cue,
        normalize=normalize,
        freq_normalize=freq_normalize,
        rgb_only=bool(config.get("rgb_only", False)),
        mode=config.get("training_mode", "rfam_core"),
        quality=config.get("dataset", {}).get("quality", "c23"),
        manipulation=manipulation,
        split="test",
        exclude_manipulation=exclude,
        return_paths=True,
    )


def _celebdf_dataset(config, transform, normalize, cue, freq_normalize, root):
    from datasets.celeb_df import CelebDFDataset

    # Test split only: the protocol never touches Celeb-DF for development.
    return CelebDFDataset(
        root=root,
        transform=transform,
        freq_cue=cue,
        normalize=normalize,
        freq_normalize=freq_normalize,
        rgb_only=bool(config.get("rgb_only", False)),
        mode=config.get("training_mode", "rfam_core"),
        split="test",
        return_paths=True,
    )


def _prepare_report(report, include_predictions=False):
    if include_predictions:
        return report
    return {k: v for k, v in report.items() if k != "predictions"}


def _format_ci(ci):
    low, high = ci
    if low is None or high is None:
        return "[n/a]"
    return f"[{low:.4f}, {high:.4f}]"


def main():
    parser = argparse.ArgumentParser(description="Multi-benchmark generalization evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-ema", action="store_true", help="Evaluate EMA weights when present")
    parser.add_argument("--ffpp-root", default=None)
    parser.add_argument("--ffpp-val-split-json", default=None)
    parser.add_argument("--ffpp-test-split-json", default=None)
    parser.add_argument("--holdout-manipulation", default=None,
                        help="LOMO hold-out (DF/F2F/FS/NT or full name)")
    parser.add_argument("--celebdf-root", default=None)
    parser.add_argument("--skip-ffpp-val", action="store_true")
    parser.add_argument("--skip-celebdf", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        raise ValueError("--output is required")

    inferencer, config, transform, normalize, cue, freq_normalize = build_eval_context(
        args.checkpoint, args.device, use_ema=args.use_ema
    )
    dataset_cfg = config.get("dataset", {}) or {}
    ffpp_root = args.ffpp_root or dataset_cfg.get("root")
    val_json = args.ffpp_val_split_json or dataset_cfg.get("val_split_json")
    holdout = args.holdout_manipulation or dataset_cfg.get("holdout_manipulation")
    test_json = args.ffpp_test_split_json
    if test_json is None and val_json:
        candidate = os.path.join(os.path.dirname(val_json), "test.json")
        if os.path.isfile(candidate):
            test_json = candidate

    reports = {}
    device = torch.device(args.device)

    if not args.skip_ffpp_val and ffpp_root and val_json:
        dataset = _ffpp_dataset(
            config, transform, normalize, cue, freq_normalize,
            ffpp_root, val_json, manipulation="all", exclude=holdout,
        )
        reports["ffpp_val"] = _prepare_report(
            evaluate_dataset(
                inferencer.model, dataset, device, inferencer.training_mode,
                batch_size=args.batch_size, num_workers=args.num_workers,
                n_bootstrap=args.n_bootstrap, seed=args.seed,
            ),
            include_predictions=args.save_predictions,
        )
        print(f"ffpp_val: {len(dataset)} frames")

    if holdout and ffpp_root and test_json:
        dataset = _ffpp_dataset(
            config, transform, normalize, cue, freq_normalize,
            ffpp_root, test_json, manipulation=holdout, exclude=None,
        )
        reports["lomo_holdout"] = _prepare_report(
            evaluate_dataset(
                inferencer.model, dataset, device, inferencer.training_mode,
                batch_size=args.batch_size, num_workers=args.num_workers,
                n_bootstrap=args.n_bootstrap, seed=args.seed,
            ),
            include_predictions=args.save_predictions,
        )
        reports["lomo_holdout"]["manipulation"] = holdout
        print(f"lomo_holdout ({holdout}): {len(dataset)} frames")

    if not args.skip_celebdf and args.celebdf_root:
        dataset = _celebdf_dataset(
            config, transform, normalize, cue, freq_normalize, args.celebdf_root
        )
        reports["celebdf_test"] = _prepare_report(
            evaluate_dataset(
                inferencer.model, dataset, device, inferencer.training_mode,
                batch_size=args.batch_size, num_workers=args.num_workers,
                n_bootstrap=args.n_bootstrap, seed=args.seed,
            ),
            include_predictions=args.save_predictions,
        )
        print(f"celebdf_test: {len(dataset)} frames")

    if not reports:
        raise SystemExit("No benchmark selected: pass --ffpp-root/--celebdf-root or check paths.")

    payload = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "use_ema": bool(args.use_ema),
        "holdout_manipulation": holdout,
        "protocol": (
            "Celeb-DF is reporting-only; checkpoint selection uses in-domain "
            "FF++/LOMO validation, never Celeb-DF."
        ),
        "benchmarks": reports,
    }
    save_report(args.output, payload)
    print("\n=== Summary ===")
    for name, report in reports.items():
        frame = report["frame"]
        video = report["video"]
        print(
            f"{name}: frame_auc={frame['auc']:.4f} "
            f"{_format_ci(frame['ci']['auc'])} | "
            f"video_auc={video['auc']:.4f} "
            f"{_format_ci(video['ci']['auc'])} "
            f"(n_videos={video['n_videos']})"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
