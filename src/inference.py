import numpy as np
import torch

from evaluation.metrics import compute_accuracy, compute_auc, compute_tdr
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from registry import FUSIONS


def _softmax(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=axis, keepdims=True)


def build_model_from_config(config):
    backbone_name = config["backbone"]["name"]
    fc_in_features = config["backbone"]["fc_in_features"]
    if backbone_name == "xception":
        backbone = XceptionBackbone(
            fc_in_features=fc_in_features,
            num_classes=2,
            pretrained=False,
            separate_stream_bn=bool(config["backbone"].get("separate_stream_bn", False)),
        )
    else:
        from models.backbones.timm_backbone import TimmBackbone
        backbone = TimmBackbone(
            model_name=backbone_name,
            fc_in_features=fc_in_features,
            num_classes=2,
            pretrained=False,
        )

    fusion_name = config["fusion"]["name"]
    if fusion_name == "mpsm":
        k = config["fusion"].get("patch_size", 5)
        fusion = FUSIONS.get(fusion_name)(k=k)
    else:
        fusion = FUSIONS.get(fusion_name)()

    frequency_stem = None
    freq_cfg = config.get("frequency", {}) or {}
    if freq_cfg.get("filter_bank", False):
        from models.frequency_stem import FrequencyFilterBank
        frequency_stem = FrequencyFilterBank(
            learnable=bool(freq_cfg.get("filter_bank_learnable", True))
        )

    attention = config.get("attention", {}) or {}
    model = Detector(
        backbone=backbone,
        fusion=fusion,
        mode=config["training_mode"],
        num_classes=2,
        attention_bottleneck_ratio=int(attention.get("bottleneck_ratio", 1) or 1),
        frequency_stem=frequency_stem,
    )
    return model


def _infer_model_from_checkpoint(ckpt):
    head_weight = ckpt["model"]["head.weight"]
    fc_in_features = head_weight.shape[1]
    num_classes = head_weight.shape[0]

    if fc_in_features == 7008:
        from models.fusion.concat import ConcatFusion
        fusion = ConcatFusion()
        config = {
            "training_mode": "rfam_core",
            "backbone": {"name": "xception", "fc_in_features": 3504},
            "fusion": {"name": "concat"},
        }
    else:
        k = int(fc_in_features ** 0.5)
        fusion = FUSIONS.get("mpsm")(k=k)
        config = {
            "training_mode": "rfam",
            "backbone": {"name": "xception", "fc_in_features": fc_in_features},
            "fusion": {"name": "mpsm", "patch_size": k},
        }

    backbone = XceptionBackbone(
        fc_in_features=config["backbone"]["fc_in_features"],
        num_classes=num_classes,
        pretrained=False,
    )
    model = Detector(
        backbone=backbone,
        fusion=fusion,
        mode=config["training_mode"],
        num_classes=num_classes,
    )
    return model, config["training_mode"]


class Inferencer:
    def __init__(self, checkpoint_path, device="cuda", use_ema=False):
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.checkpoint = ckpt
        self.training_mode = ckpt.get("training_mode", "rfam_core")
        self.config = ckpt.get("config", None)

        if "config" in ckpt:
            self.model = build_model_from_config(ckpt["config"])
        else:
            self.model, self.training_mode = _infer_model_from_checkpoint(ckpt)

        weights = ckpt["model"]
        if use_ema:
            if "ema" not in ckpt:
                raise ValueError(
                    f"{checkpoint_path} has no EMA weights; resume/run with "
                    "training.ema_decay > 0 or pass --use-ema only when present."
                )
            weights = ckpt["ema"]
        self.model.load_state_dict(weights, strict=False)
        has_rfam_in_model = any(k.startswith("rfam_low.") for k in weights)
        if not has_rfam_in_model and "rfam_low" in ckpt:
            self.model.rfam_low.load_state_dict(ckpt["rfam_low"])
            self.model.rfam_mid.load_state_dict(ckpt["rfam_mid"])
            self.model.rfam_high.load_state_dict(ckpt["rfam_high"])

        self.model = self.model.to(self.device)
        self.model.eval()

    def _forward_batch(self, batch):
        rgb, freq = batch[0], batch[1]
        rgb = rgb.to(self.device)
        freq = freq.to(self.device)
        with torch.no_grad():
            if getattr(self.model, "mode", None) == "rfam_core":
                output = self.model(rgb, freq, doubled=False)
            else:
                output = self.model(rgb, freq)
        return output

    def run(self, data_loader, output_dir=None):
        self.model.eval()
        all_logits = []
        all_labels = []
        all_paths = []

        for batch in data_loader:
            rgb = batch[0]
            paths = batch[-1] if isinstance(batch[-1], list) else [""] * rgb.size(0)
            labels = batch[2]

            output = self._forward_batch(batch)
            logits = output["logits"].detach().cpu().numpy()

            all_logits.append(logits)
            all_labels.append(labels.cpu().numpy() if torch.is_tensor(labels) else np.array(labels))
            all_paths.extend(paths)

        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)

        scores = _softmax(all_logits)[:, 1]

        metrics = {
            "accuracy": compute_accuracy(scores, all_labels),
            "auc": compute_auc(scores, all_labels),
            "tdr": compute_tdr(scores, all_labels),
        }

        predictions = list(zip(all_paths, scores.tolist(), all_labels.astype(int).tolist()))
        return metrics, predictions

    def generate_heatmaps(self, data_loader, output_dir):
        import os

        from visualization.heatmaps import generate_attention_heatmap

        os.makedirs(output_dir, exist_ok=True)
        self.model.eval()

        for batch_idx, batch in enumerate(data_loader):
            rgb, freq = batch[0], batch[1]
            paths = batch[-1] if isinstance(batch[-1], list) else [""] * rgb.size(0)

            for i in range(rgb.size(0)):
                img = rgb[i].cpu()
                f_cue = freq[i].cpu()
                heatmap = generate_attention_heatmap(self.model, img, f_cue)

                base = os.path.basename(paths[i]) if paths[i] else f"batch{batch_idx}_idx{i}.png"
                save_path = os.path.join(output_dir, f"heatmap_{base}")
                try:
                    import matplotlib.pyplot as plt
                    plt.imsave(save_path, heatmap)
                except ImportError:
                    pass


def main():
    import argparse
    import json
    import os

    from torch.utils.data import DataLoader

    from frequency.dct import FrequencyCue
    from transforms.augmentations import get_augmentation, get_normalize

    parser = argparse.ArgumentParser(description="RFAM / RFAMxCORE Inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--data-root", type=str, required=True, help="Dataset root")
    parser.add_argument("--split-json", type=str, default=None,
                        help="Dataset split JSON (for FF++)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results/heatmaps")
    parser.add_argument("--heatmap", action="store_true", help="Generate attention heatmaps")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "all"],
                        help="Celeb-DF split: train, test, or all")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--use-ema", action="store_true",
                        help="Load the EMA weights stored in the checkpoint")
    parser.add_argument("--manipulation", type=str, default="all",
                        choices=["all", "DF", "F2F", "FS", "NT"],
                        help="FF++ manipulation type to evaluate (default: all)")
    parser.add_argument("--quality", type=str, default="c23", choices=["c23", "c40"],
                        help="FF++ compression quality (default: c23)")
    args = parser.parse_args()

    freq_cue = FrequencyCue(alpha=0.33, mode="highpass")
    transform = get_augmentation(name="None", include_normalize=False)
    normalize = get_normalize(norm="imagenet")

    inferencer = Inferencer(args.checkpoint, device=args.device, use_ema=args.use_ema)
    training_mode = inferencer.training_mode

    if args.split_json:
        from datasets.ff import FFppDataset
        dataset = FFppDataset(
            root=args.data_root,
            split_json=args.split_json,
            transform=transform,
            freq_cue=freq_cue,
            normalize=normalize,
            mode=training_mode,
            manipulation=args.manipulation,
            quality=args.quality,
        )
        dataset.imgs = dataset.imgs
    else:
        from datasets.celeb_df import CelebDFDataset
        dataset = CelebDFDataset(
            root=args.data_root,
            transform=transform,
            freq_cue=freq_cue,
            normalize=normalize,
            mode=training_mode,
            split=args.split,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    metrics, predictions = inferencer.run(loader)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"AUC: {metrics['auc']:.4f}")
    for threshold, tdr in metrics.get("tdr", {}).items():
        print(f"TDR@FPR={threshold}: {tdr:.4f}")

    if args.output_dir:
        import os
        os.makedirs(args.output_dir, exist_ok=True)
        results_path = os.path.join(args.output_dir, "metrics.json")
        serializable = {
            "accuracy": metrics["accuracy"],
            "auc": metrics["auc"],
            "tdr": {str(k): v for k, v in metrics["tdr"].items()},
        }
        with open(results_path, "w") as f:
            json.dump(serializable, f, indent=2)

        preds_path = os.path.join(args.output_dir, "predictions.json")
        preds_list = [
            {"path": path, "score": score, "label": label}
            for path, score, label in predictions
        ]
        with open(preds_path, "w") as f:
            json.dump(preds_list, f, indent=2)

        if args.heatmap:
            heatmap_dir = os.path.join(args.output_dir, "heatmaps")
            inferencer.generate_heatmaps(loader, heatmap_dir)
            print(f"Heatmaps saved to {heatmap_dir}")


if __name__ == "__main__":
    main()
