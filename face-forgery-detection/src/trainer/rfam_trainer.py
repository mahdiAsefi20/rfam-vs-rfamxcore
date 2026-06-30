import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from trainer.common import AverageMeterDict


def _softmax(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=axis, keepdims=True)


def _evaluate(output, label):
    output = _softmax(output)
    pred_idx = np.argmax(output, axis=1)
    acc = np.sum(pred_idx == label) / len(label)
    try:
        auc = roc_auc_score(label, 1 - output[:, 0])
    except Exception:
        auc = 0.0
    return acc, auc


class RFAMTrainer:
    def __init__(self, model, train_loader, val_loader, optimizer,
                 loss_composite, config, device=None, log_interval=50,
                 mlflow_log_fn=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_composite = loss_composite
        self.config = config
        self.log_interval = log_interval
        self.mlflow_log_fn = mlflow_log_fn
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

    def _reshape_gt_sim(self, gt_sim):
        b = gt_sim.shape[0]
        k = self.model.fusion.k
        return gt_sim.view(b, 1, k * k, k * k).mean(dim=2).view(b, 1, k, k)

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
        parts.append(f"auc={meters.avg('auc'):.4f}")
        parts.append(f"{elapsed:.0f}s/{eta:.0f}s")
        print("  ".join(parts))

        if self.mlflow_log_fn is not None:
            log_data = {"batch_loss": meters.avg("loss")}
            for name in loss_dict:
                log_data[f"batch_loss_{name}"] = meters.avg(f"loss_{name}")
            log_data["batch_acc"] = meters.avg("acc")
            log_data["batch_auc"] = meters.avg("auc")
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

        print(f"\n{'='*60}")
        epochs_total = self.config.get("training", {}).get("epochs", "?")
        print(f"Epoch {epoch+1}/{epochs_total}  |  {num_batches} batches")
        print(f"{'='*60}")

        for batch_idx, batch in enumerate(self.train_loader):
            rgb, freq, label, gt_sim = self._process_batch(batch)
            n = label.size(0)
            gt_sim = self._reshape_gt_sim(gt_sim)

            self.optimizer.zero_grad()

            if self.amp_enabled:
                with torch.amp.autocast(device_type=self.device.type):
                    model_out = self.model(rgb, freq)
                    model_out["gt_sim"] = gt_sim
                    total_loss, loss_dict = self.loss_composite(model_out, label)
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                model_out = self.model(rgb, freq)
                model_out["gt_sim"] = gt_sim
                total_loss, loss_dict = self.loss_composite(model_out, label)
                total_loss.backward()
                self.optimizer.step()

            logits = model_out["logits"].detach().cpu().numpy()
            label_np = label.detach().cpu().numpy()
            acc, auc = _evaluate(logits, label_np)

            metrics = {"loss": total_loss.item()}
            for name, val in loss_dict.items():
                metrics[f"loss_{name}"] = val.item()
            metrics["acc"] = acc
            metrics["auc"] = auc
            meters.update(metrics, n)

            self._log_step(meters, loss_dict, batch_idx, num_batches, epoch, start)

        elapsed = time.time() - start
        summary = (
            f"Epoch {epoch+1} done  |  "
            f"loss={meters.avg('loss'):.4f}  "
            f"acc={meters.avg('acc'):.4f}  "
            f"auc={meters.avg('auc'):.4f}  "
            f"time={elapsed:.0f}s"
        )
        print(summary)

        result = {
            "loss": meters.avg("loss"),
            "acc": meters.avg("acc"),
            "auc": meters.avg("auc"),
            "time": elapsed,
        }
        for name in loss_dict:
            result[f"loss_{name}"] = meters.avg(f"loss_{name}")

        return result

    def validate(self, epoch):
        self.model.eval()
        meters = AverageMeterDict()

        start = time.time()

        with torch.no_grad():
            for batch in self.val_loader:
                rgb, freq, label, gt_sim = self._process_batch(batch)
                n = label.size(0)
                gt_sim = self._reshape_gt_sim(gt_sim)

                model_out = self.model(rgb, freq)
                model_out["gt_sim"] = gt_sim
                total_loss, loss_dict = self.loss_composite(model_out, label)

                logits = model_out["logits"].detach().cpu().numpy()
                label_np = label.detach().cpu().numpy()
                acc, auc = _evaluate(logits, label_np)

                metrics = {"loss": total_loss.item()}
                metrics["acc"] = acc
                metrics["auc"] = auc
                meters.update(metrics, n)

        elapsed = time.time() - start
        summary = (
            f"Val {epoch+1} done  |  "
            f"loss={meters.avg('loss'):.4f}  "
            f"acc={meters.avg('acc'):.4f}  "
            f"auc={meters.avg('auc'):.4f}  "
            f"time={elapsed:.0f}s"
        )
        print(summary)

        return {
            "loss": meters.avg("loss"),
            "acc": meters.avg("acc"),
            "auc": meters.avg("auc"),
        }

    def train(self, start_epoch=0, num_epochs=1):
        for epoch in range(start_epoch, num_epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
        return train_metrics, val_metrics
