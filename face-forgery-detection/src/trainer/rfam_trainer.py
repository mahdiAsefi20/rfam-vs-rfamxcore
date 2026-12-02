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


def _compute_auc(all_labels, all_scores):
    try:
        score = roc_auc_score(all_labels, all_scores)
        if np.isnan(score):
            return 0.0
        return float(score)
    except Exception:
        return 0.0


class RFAMTrainer:
    def __init__(self, model, train_loader, val_loader, optimizer,
                 loss_composite, config, device=None, log_interval=50,
                 mlflow_log_fn=None, ema=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_composite = loss_composite
        self.config = config
        self.log_interval = log_interval
        self.mlflow_log_fn = mlflow_log_fn
        self.ema = ema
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

    def _process_batch(self, batch):
        rgb, freq, label, gt_sim, _path = batch
        rgb = rgb.to(self.device)
        freq = freq.to(self.device)
        label = label.to(self.device).long()
        gt_sim = gt_sim.to(self.device)
        return rgb, freq, label, gt_sim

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
        meters = AverageMeterDict()
        start = time.time()
        num_batches = len(self.train_loader)
        all_labels = []
        all_scores = []

        print(f"\n{'='*60}")
        epochs_total = self.config.get("training", {}).get("epochs", "?")
        print(f"Epoch {epoch+1}/{epochs_total}  |  {num_batches} batches")
        print(f"{'='*60}")

        for batch_idx, batch in enumerate(self.train_loader):
            rgb, freq, label, gt_sim = self._process_batch(batch)
            n = label.size(0)

            self.optimizer.zero_grad()

            if self.amp_enabled:
                with torch.amp.autocast(device_type=self.device.type):
                    model_out = self.model(rgb, freq)
                    model_out["gt_sim"] = gt_sim
                    total_loss, loss_dict = self.loss_composite(model_out, label)
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.ema is not None:
                    self.ema.update(self.model)
            else:
                model_out = self.model(rgb, freq)
                model_out["gt_sim"] = gt_sim
                total_loss, loss_dict = self.loss_composite(model_out, label)
                total_loss.backward()
                self.optimizer.step()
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
                rgb, freq, label, gt_sim = self._process_batch(batch)
                n = label.size(0)

                model_out = self.model(rgb, freq)
                model_out["gt_sim"] = gt_sim
                total_loss, loss_dict = self.loss_composite(model_out, label)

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
