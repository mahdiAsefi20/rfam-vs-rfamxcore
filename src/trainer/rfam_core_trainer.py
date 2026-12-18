import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from evaluation.metrics import compute_fake_prob_gap, compute_tdr
from trainer.common import AverageMeterDict, format_epoch_summary, mean_feature_norm


def _softmax(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=axis, keepdims=True)


def _compute_accuracy(output, label):
    output = _softmax(output)
    pred_idx = np.argmax(output, axis=1)
    return np.sum(pred_idx == label) / len(label)


def _resolve_accum_steps(config):
    training = config.get("training", {}) or {}
    steps = training.get("accum_steps", 1)
    if steps is None:
        return 1
    steps = int(steps)
    if steps < 1:
        raise ValueError(f"training.accum_steps must be >= 1, got {steps}")
    return steps


def _resolve_frozen_bn_blocks(config):
    training = config.get("training", {}) or {}
    n = training.get("freeze_early_bn_blocks", 0)
    if n is None:
        return 0
    n = int(n)
    if n < 0:
        raise ValueError(f"training.freeze_early_bn_blocks must be >= 0, got {n}")
    return n


def _early_bn_modules(model, num_blocks):
    """BatchNorm modules in the first `num_blocks` backbone stages.

    Stages map to the Detector's dual-stream slices: 1 -> block_1
    (conv1/bn1/conv2/bn2 + block1-3, i.e. the low-level slice), 2 adds
    block_2 (block4-11, mid slice), 3+ adds block_3 (block12/conv3/bn3/
    conv4/bn4, high slice). 0 returns []. Only backbone BNs (mixed
    RGB/frequency running stats) are frozen; attention BNs stay live.
    """
    if num_blocks <= 0:
        return []
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return []
    import torch.nn as nn

    from models.backbones.dual_bn import DualBatchNorm2d

    stage_attrs = [
        ["conv1", "bn1", "conv2", "bn2", "block1", "block2", "block3"],
        ["block4", "block5", "block6", "block7", "block8", "block9",
         "block10", "block11"],
        ["block12", "conv3", "bn3", "conv4", "bn4"],
    ]
    mods = []
    for stage in stage_attrs[: max(0, min(num_blocks, len(stage_attrs)))]:
        for attr in stage:
            m = getattr(backbone, attr, None)
            if m is None:
                continue
            for sub in m.modules():
                if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                                    nn.SyncBatchNorm, DualBatchNorm2d)):
                    mods.append(sub)
    # Deduplicate while preserving order.
    seen, uniq = set(), []
    for m in mods:
        if id(m) not in seen:
            seen.add(id(m))
            uniq.append(m)
    return uniq


def _set_bn_frozen(bn_modules, frozen=True):
    for bn in bn_modules:
        if frozen:
            bn.eval()
            for p in bn.parameters():
                p.requires_grad_(False)
        else:
            for p in bn.parameters():
                p.requires_grad_(True)


def _compute_auc(all_labels, all_scores):
    try:
        score = roc_auc_score(all_labels, all_scores)
        if np.isnan(score):
            return 0.0
        return float(score)
    except Exception:
        return 0.0


class RFAMxCORETrainer:
    def __init__(self, model, train_loader, val_loader, optimizer,
                 loss_composite, config, device=None, log_interval=50,
                 mlflow_log_fn=None, record_batch_history=False, ema=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_composite = loss_composite
        self.config = config
        self.log_interval = log_interval
        self.mlflow_log_fn = mlflow_log_fn
        self.record_batch_history = record_batch_history
        self.ema = ema
        self.batch_history = []
        self.global_step = 0

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.model = self.model.to(self.device)

        amp_enabled = self.config.get("training", {}).get("amp", False)
        if amp_enabled and torch.cuda.is_available():
            self.scaler = torch.amp.GradScaler()
            self.amp_enabled = True
        else:
            self.scaler = None
            self.amp_enabled = False

        # Larger effective batch via accumulation (default 1 = legacy per-batch
        # stepping; effective batch = batch_size * accum_steps).
        self.accum_steps = _resolve_accum_steps(self.config)
        # Frozen early normalization blocks (default 0 = legacy, all BNs live).
        self.freeze_early_bn_blocks = _resolve_frozen_bn_blocks(self.config)
        self._frozen_bns = _early_bn_modules(self.model, self.freeze_early_bn_blocks)
        if self._frozen_bns:
            _set_bn_frozen(self._frozen_bns, frozen=True)

    @property
    def effective_batch_size(self):
        try:
            bs = int(self.config.get("training", {}).get("batch_size", 0))
        except Exception:
            bs = 0
        return bs * self.accum_steps if bs else self.accum_steps

    def _apply_frozen_bn_eval(self):
        # model.train() flips all BNs to train mode; pin frozen early BNs back
        # to eval so their mixed RGB/frequency running stats don't drift.
        for bn in self._frozen_bns:
            bn.eval()

    @staticmethod
    def _is_doubled_batch(batch):
        return isinstance(batch[0], (list, tuple))

    def _process_batch(self, batch):
        if len(batch) == 3:
            rgb, freq, label = batch
            gt_sim = None
        else:
            rgb, freq, label, gt_sim = batch[:4]
        doubled = self._is_doubled_batch(batch)
        if doubled:
            # Doubled TwoTransform batch: concatenation of two equal view
            # halves, hence even by construction.
            n_views = len(rgb) if isinstance(rgb, (list, tuple)) else 2
            rgb = torch.cat(rgb, dim=0)
            freq = torch.cat(freq, dim=0)
            label = torch.cat([label, label], dim=0)
            if gt_sim is not None:
                if torch.is_tensor(gt_sim) and gt_sim.dim() == 4:
                    # Collated [B, V, k, k] -> [V*B, k, k] in view-major order
                    # to match torch.cat over the two view halves.
                    gt_sim = gt_sim.permute(1, 0, 2, 3).reshape(
                        -1, gt_sim.shape[-2], gt_sim.shape[-1]
                    )
                    if gt_sim.shape[0] != n_views * label.shape[0] // 2:
                        raise ValueError(
                            f"Similarity target has {gt_sim.shape[0]} rows for "
                            f"{n_views * (label.shape[0] // 2)} doubled views"
                        )
                elif torch.is_tensor(gt_sim) and gt_sim.dim() == 3:
                    # Single target shared by both views.
                    gt_sim = torch.cat([gt_sim, gt_sim], dim=0)
                else:
                    raise ValueError(
                        "Unsupported similarity target batch type/shape for "
                        f"doubled views: {type(gt_sim)}"
                    )
        rgb = rgb.to(self.device)
        freq = freq.to(self.device)
        label = label.to(self.device).long()
        if gt_sim is not None:
            gt_sim = gt_sim.to(self.device)
            return rgb, freq, label, gt_sim
        return rgb, freq, label

    def _log_step(self, meters, loss_dict, batch_idx, num_batches, epoch, start):
        self.global_step += 1
        if (batch_idx + 1) % self.log_interval != 0:
            return

        elapsed = time.time() - start
        rate = (batch_idx + 1) / max(elapsed, 1e-8)
        eta = (num_batches - batch_idx - 1) / rate if rate > 0 else 0

        parts = [
            f"[{epoch+1}/{batch_idx+1}/{num_batches}]",
            f"loss={meters.avg('loss'):.4f}",
        ]
        for name in loss_dict:
            parts.append(f"{name}={meters.avg(f'loss_{name}'):.4f}")
        parts.append(f"acc={meters.avg('acc'):.4f}")
        parts.append(f"{elapsed:.0f}s/{eta:.0f}s")
        print("  ".join(parts))

        if self.mlflow_log_fn is not None:
            log_data = {"batch_loss": meters.avg("loss")}
            for name in loss_dict:
                log_data[f"batch_loss_{name}"] = meters.avg(f"loss_{name}")
            log_data["batch_acc"] = meters.avg("acc")
            log_data["learning_rate"] = self.optimizer.param_groups[0]["lr"]
            self.mlflow_log_fn(
                {f"train/{k}": v for k, v in log_data.items()},
                step=self.global_step,
            )

    def train_epoch(self, epoch):
        self.model.train()
        self._apply_frozen_bn_eval()
        meters = AverageMeterDict()
        start = time.time()
        num_batches = len(self.train_loader)
        all_labels = []
        all_scores = []
        if self.record_batch_history:
            self.batch_history = []

        print(f"\n{'='*60}")
        epochs_total = self.config.get("training", {}).get("epochs", "?")
        print(f"Epoch {epoch+1}/{epochs_total}  |  {num_batches} batches")
        print(f"{'='*60}")

        accum = max(1, int(self.accum_steps))
        self.optimizer.zero_grad()
        for batch_idx, batch in enumerate(self.train_loader):
            doubled = self._is_doubled_batch(batch)
            processed = self._process_batch(batch)
            if len(processed) == 4:
                rgb, freq, label, gt_sim = processed
            else:
                rgb, freq, label = processed
                gt_sim = None
            n = label.size(0)

            is_step = ((batch_idx + 1) % accum == 0) or (batch_idx + 1 == num_batches)

            if self.amp_enabled:
                with torch.amp.autocast(device_type=self.device.type):
                    model_out = self.model(rgb, freq, doubled=doubled)
                    if gt_sim is not None:
                        model_out["gt_sim"] = gt_sim
                    total_loss, loss_dict = self.loss_composite(model_out, label)
                # Scale by 1/accum so the accumulated gradient matches the
                # large-batch mean; meters still log the unscaled loss.
                self.scaler.scale(total_loss / accum).backward()
                if is_step:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    if self.ema is not None:
                        self.ema.update(self.model)
            else:
                model_out = self.model(rgb, freq, doubled=doubled)
                if gt_sim is not None:
                    model_out["gt_sim"] = gt_sim
                total_loss, loss_dict = self.loss_composite(model_out, label)
                (total_loss / accum).backward()
                if is_step:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    if self.ema is not None:
                        self.ema.update(self.model)

            logits = model_out["logits"].detach().cpu().numpy()
            label_np = label.detach().cpu().numpy()
            output = _softmax(logits)
            acc = _compute_accuracy(logits, label_np)

            all_labels.append(label_np)
            all_scores.append(1 - output[:, 0])

            metrics = {"loss": total_loss.item()}
            for name, val in loss_dict.items():
                metrics[f"loss_{name}"] = val.item()
            metrics["acc"] = acc
            metrics["feat_norm"] = mean_feature_norm(model_out)
            meters.update(metrics, n)
            if self.record_batch_history:
                self.batch_history.append(metrics)

            self._log_step(meters, loss_dict, batch_idx, num_batches, epoch, start)

        labels_np = np.concatenate(all_labels)
        scores_np = np.concatenate(all_scores)
        epoch_auc = _compute_auc(labels_np, scores_np)
        gap_metrics = compute_fake_prob_gap(scores_np, labels_np)
        tdr_metrics = compute_tdr(scores_np, labels_np)
        elapsed = time.time() - start
        summary = format_epoch_summary(
            "Epoch", epoch, meters.avg("loss"), meters.avg("acc"),
            epoch_auc, gap_metrics, meters.avg("feat_norm"), elapsed,
        )
        print(summary)

        result = {
            "loss": meters.avg("loss"),
            "acc": meters.avg("acc"),
            "auc": epoch_auc,
            "feat_norm": meters.avg("feat_norm"),
            "time": elapsed,
            **gap_metrics,
        }
        for thr, val in tdr_metrics.items():
            result[f"tdr_{thr}"] = val
        for name in loss_dict:
            result[f"loss_{name}"] = meters.avg(f"loss_{name}")

        return result

    def validate(self, epoch):
        self.model.eval()
        meters = AverageMeterDict()
        all_labels = []
        all_scores = []

        start = time.time()

        with torch.no_grad():
            for batch in self.val_loader:
                doubled = self._is_doubled_batch(batch)
                processed = self._process_batch(batch)
                if len(processed) == 4:
                    rgb, freq, label, gt_sim = processed
                else:
                    rgb, freq, label = processed
                    gt_sim = None
                n = label.size(0)

                model_out = self.model(rgb, freq, doubled=doubled)
                if gt_sim is not None:
                    model_out["gt_sim"] = gt_sim
                total_loss, loss_dict = self.loss_composite(model_out, label, training=False)

                logits = model_out["logits"].detach().cpu().numpy()
                label_np = label.detach().cpu().numpy()
                output = _softmax(logits)
                acc = _compute_accuracy(logits, label_np)

                all_labels.append(label_np)
                all_scores.append(1 - output[:, 0])

                metrics = {"loss": total_loss.item()}
                metrics["acc"] = acc
                metrics["feat_norm"] = mean_feature_norm(model_out)
                meters.update(metrics, n)

        labels_np = np.concatenate(all_labels)
        scores_np = np.concatenate(all_scores)
        epoch_auc = _compute_auc(labels_np, scores_np)
        gap_metrics = compute_fake_prob_gap(scores_np, labels_np)
        tdr_metrics = compute_tdr(scores_np, labels_np)
        elapsed = time.time() - start
        summary = format_epoch_summary(
            "Val", epoch, meters.avg("loss"), meters.avg("acc"),
            epoch_auc, gap_metrics, meters.avg("feat_norm"), elapsed,
        )
        print(summary)

        result = {
            "loss": meters.avg("loss"),
            "acc": meters.avg("acc"),
            "auc": epoch_auc,
            "feat_norm": meters.avg("feat_norm"),
            **gap_metrics,
        }
        for thr, val in tdr_metrics.items():
            result[f"tdr_{thr}"] = val
        return result

    def train(self, start_epoch=0, num_epochs=1):
        for epoch in range(start_epoch, num_epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
        return train_metrics, val_metrics
