import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from evaluation.metrics import compute_fake_prob_gap, compute_tdr
from trainer.common import AverageMeterDict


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


class RFAMxCORETrainer:
    def __init__(self, model, train_loader, val_loader, optimizer,
                 loss_composite, config, device=None, log_interval=50,
                 mlflow_log_fn=None, record_batch_history=False):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_composite = loss_composite
        self.config = config
        self.log_interval = log_interval
        self.mlflow_log_fn = mlflow_log_fn
        self.record_batch_history = record_batch_history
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

    @staticmethod
    def _is_doubled_batch(batch):
        return isinstance(batch[0], (list, tuple))

    def _process_batch(self, batch):
        rgb, freq, label = batch
        doubled = self._is_doubled_batch(batch)
        if doubled:
            rgb = torch.cat(rgb, dim=0)
            freq = torch.cat(freq, dim=0)
            label = torch.cat([label, label], dim=0)
        rgb = rgb.to(self.device)
        freq = freq.to(self.device)
        label = label.to(self.device).long()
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

        for batch_idx, batch in enumerate(self.train_loader):
            doubled = self._is_doubled_batch(batch)
            rgb, freq, label = self._process_batch(batch)
            n = label.size(0)

            self.optimizer.zero_grad()

            if self.amp_enabled:
                with torch.amp.autocast(device_type=self.device.type):
                    model_out = self.model(rgb, freq, doubled=doubled)
                    total_loss, loss_dict = self.loss_composite(model_out, label)
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                model_out = self.model(rgb, freq, doubled=doubled)
                total_loss, loss_dict = self.loss_composite(model_out, label)
                total_loss.backward()
                self.optimizer.step()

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
        summary = (
            f"Epoch {epoch+1} done  |  "
            f"loss={meters.avg('loss'):.4f}  "
            f"acc={meters.avg('acc'):.4f}  "
            f"auc={epoch_auc:.4f}  "
            f"gap={gap_metrics['gap']:.4f}  "
            f"(fake|real={gap_metrics['p_fake_given_real']:.3f} "
            f"fake|fake={gap_metrics['p_fake_given_fake']:.3f})  "
            f"time={elapsed:.0f}s"
        )
        print(summary)

        result = {
            "loss": meters.avg("loss"),
            "acc": meters.avg("acc"),
            "auc": epoch_auc,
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
                rgb, freq, label = self._process_batch(batch)
                n = label.size(0)

                model_out = self.model(rgb, freq, doubled=doubled)
                total_loss, loss_dict = self.loss_composite(model_out, label, training=False)

                logits = model_out["logits"].detach().cpu().numpy()
                label_np = label.detach().cpu().numpy()
                output = _softmax(logits)
                acc = _compute_accuracy(logits, label_np)

                all_labels.append(label_np)
                all_scores.append(1 - output[:, 0])

                metrics = {"loss": total_loss.item()}
                metrics["acc"] = acc
                meters.update(metrics, n)

        labels_np = np.concatenate(all_labels)
        scores_np = np.concatenate(all_scores)
        epoch_auc = _compute_auc(labels_np, scores_np)
        gap_metrics = compute_fake_prob_gap(scores_np, labels_np)
        tdr_metrics = compute_tdr(scores_np, labels_np)
        elapsed = time.time() - start
        summary = (
            f"Val {epoch+1} done  |  "
            f"loss={meters.avg('loss'):.4f}  "
            f"acc={meters.avg('acc'):.4f}  "
            f"auc={epoch_auc:.4f}  "
            f"gap={gap_metrics['gap']:.4f}  "
            f"(fake|real={gap_metrics['p_fake_given_real']:.3f} "
            f"fake|fake={gap_metrics['p_fake_given_fake']:.3f})  "
            f"time={elapsed:.0f}s"
        )
        print(summary)

        result = {
            "loss": meters.avg("loss"),
            "acc": meters.avg("acc"),
            "auc": epoch_auc,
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
