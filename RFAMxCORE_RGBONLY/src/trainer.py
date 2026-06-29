from tqdm import tqdm
import numpy as np
import torch
import os, time
import torch.nn.functional as F
from utils import AverageMeter, evaluate, EmptyWith, log_print
import mlflow

class Trainer(object):
    def __init__(self,
        train_loader=None, 
        test_loader=None,
        model=None, 
        optimizer=None,
        rfam_low=None,
        rfam_mid=None,
        rfam_high=None,
        loss_fn=None, 
        consistency_fn=None,
        consistency_rate=1.0,
        log_interval=100, 
        best_recond={"acc":0,"auc":0,"epoch":-1},
        save_dir="ckpt/test",
        exp_name="test",
        amp=False):
        self.train_loader=train_loader
        self.test_loader=test_loader
        self.model=model
        self.optimizer=optimizer
        self.rfam_low=rfam_low
        self.rfam_mid=rfam_mid
        self.rfam_high=rfam_high
        self.loss_fn=loss_fn
        self.consistency_fn=consistency_fn
        self.consistency_rate=consistency_rate
        self.log_interval=log_interval
        self.best_record = best_recond
        self.save_dir = save_dir
        self.exp_name = exp_name
        self.amp = amp

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                self.model = torch.nn.DataParallel(self.model)

        # Fix: Initialize GradScaler once to persist scaling factor over epochs
        if self.amp:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

    def train_epoch(self, epoch):
        self.model.train()
        self.rfam_low.train()
        self.rfam_mid.train()
        self.rfam_high.train()

        train_loss_ce = AverageMeter()
        train_loss_consistency = AverageMeter()
        train_loss = AverageMeter()
        train_acc = AverageMeter()
        train_auc = AverageMeter()
        feature_norm = AverageMeter()
        mid_feature_norm = AverageMeter()

        start_time = time.time()

        for batch_idx, (rgb_data, freq_data, label) in enumerate(self.train_loader):
            if type(rgb_data) is list:
                rgb_data = torch.cat(rgb_data, dim=0)
                freq_data = torch.cat(freq_data, dim=0)
                label = torch.cat([label, label], dim=0)
            rgb_data = rgb_data.to(self.device)
            freq_data = freq_data.to(self.device)
            label = label.to(self.device)
            N = label.size(0)

            self.optimizer.zero_grad()

            # Fix: `torch.amp.autocast` will crash without a required device positional arg in modern pytorch
            if self.amp:
                amp_class = torch.cuda.amp.autocast
            else:
                amp_class = EmptyWith

            with amp_class():
####################################--Start--##########################################
                # Fix: Unwrap module for manual block invocation if DataParallel was applied
                model = self.model.module if hasattr(self.model, "module") else self.model

                # RFAM Forward
                U1_low = model.block_1(rgb_data)
                x1 = U1_low

                U1_mid, mid_feature = model.block_2(x1)
                x1 = U1_mid

                U1_high = model.block_3(x1)
                x1 = U1_high

                # Fuse Features
                U_low = U1_low
                U_mid = U1_mid
                U_high = U1_high

                output_size = U_high.shape[-1]

                U_low_resized = F.interpolate(U_low, size=(output_size, output_size), mode='bicubic', align_corners=False)
                U_mid_resized = F.interpolate(U_mid, size=(output_size, output_size), mode='bicubic', align_corners=False)

                feature = torch.cat((U_low_resized, U_mid_resized, U_high), 1)

                feature, outputs = model.block_4(feature)
####################################--End--##########################################
                mid_feature_norm.update(torch.mean(torch.sqrt(torch.sum(mid_feature*mid_feature, dim=1))).item(), N)
                feature_norm.update(torch.mean(torch.sqrt(torch.sum(feature*feature, dim=1))).item(), N)
                loss_ce = self.loss_fn(outputs, label)
                if self.consistency_fn is not None:
                    last_loss_consistency = self.consistency_fn(feature)
                    mid_loss_consistency = self.consistency_fn(mid_feature)
                    loss_consistency = (self.consistency_rate * 0.3 * mid_loss_consistency) + (self.consistency_rate * 0.7 * last_loss_consistency)
                    loss = loss_consistency + loss_ce
                else:
                    loss = loss_ce

            # backward
            if self.amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            outputs = outputs.data.cpu().numpy()
            label = label.data.cpu().numpy()
            acc, auc, tdr = evaluate(outputs, label)
            train_loss_ce.update(loss_ce.item(), N)
            if self.consistency_fn is not None:
                train_loss_consistency.update(loss_consistency.item(), N)
            train_loss.update(loss.item(), N)
            train_acc.update(acc, N)
            train_auc.update(auc, N)

            if (batch_idx + 1) % self.log_interval == 0:
                if self.consistency_fn is not None:
                    msg = '[{}][train] [epoch {}], [iter {} / {}], [loss {:.8f}],[loss ce {:.8f}],[loss consistency {:.8f}], [acc {:.5f}],[auc {:.5f}], [time used {:.1f}], [time left {:.1f}], [feature norm {}]'.format(
                        self.exp_name, epoch, batch_idx, len(self.train_loader), train_loss.avg, train_loss_ce.avg, train_loss_consistency.avg, train_acc.avg, train_auc.avg,
                        (time.time()-start_time)/60, (time.time()-start_time)/60/(batch_idx+1)*(len(self.train_loader)-batch_idx-1), feature_norm.avg)
                else:
                    msg = '[{}][train] [epoch {}], [iter {} / {}], [loss {:.8f}], [acc {:.5f}],[auc {:.5f}], [time used {:.0f}], [time left {:.0f}], [feature norm {}]'.format(
                        self.exp_name, epoch, batch_idx, len(self.train_loader), train_loss.avg, train_acc.avg, train_auc.avg,
                        (time.time()-start_time)/60, (time.time()-start_time)/60/(batch_idx+1)*(len(self.train_loader)-batch_idx-1), feature_norm.avg)
                log_print(msg)

        elapsed = (time.time() - start_time) / 60
        if self.consistency_fn is not None:
            msg = '[{}][train][epoch {}], [loss {:.8f}], [loss ce {:.8f}],[loss consistency {:.8f}],[acc {:.5f}], [auc {:.5f}], [time {:.0f}], [lr {:.5f}],[feature norm {}]'.format(
                self.exp_name, epoch, train_loss.avg, train_loss_ce.avg, train_loss_consistency.avg, train_acc.avg, train_auc.avg,
                elapsed, self.optimizer.param_groups[0]['lr'], feature_norm.avg)
        else:
            msg = '[{}][train] [epoch {}], [loss {:.8f}], [acc {:.5f}], [auc {:.5f}], [time {:.0f}], [lr {:.5f}], [feature norm {}]'.format(
                self.exp_name, epoch, train_loss.avg, train_acc.avg, train_auc.avg,
                elapsed, self.optimizer.param_groups[0]['lr'], feature_norm.avg)
        log_print(msg)

        # MLflow: log train metrics at end of epoch
        mlflow.log_metrics({
            "train/loss":             train_loss.avg,
            "train/loss_ce":          train_loss_ce.avg,
            "train/loss_consistency": train_loss_consistency.avg if self.consistency_fn is not None else 0.0,
            "train/acc":              train_acc.avg,
            "train/auc":              train_auc.avg,
            "train/feature_norm":     feature_norm.avg,
            "train/mid_feature_norm": mid_feature_norm.avg,
            "train/lr":               self.optimizer.param_groups[0]['lr'],
            "train/epoch_time_min":   elapsed,
        }, step=epoch)

    def test_epoch(self, epoch):
        self.model.eval()
        self.rfam_low.eval()
        self.rfam_mid.eval()
        self.rfam_high.eval()
        start_time = time.time()
        val_loss = AverageMeter()
        feature_norm = AverageMeter()
        mid_feature_norm = AverageMeter()
        outputs = []
        labels = []

        with torch.no_grad():
            for batch_idx, (rgb_data, freq_data, label) in tqdm(enumerate(self.test_loader), total=len(self.test_loader)):
                # Fix: Safeguard against validation loaders dropping list transforms
                if type(rgb_data) is list:
                    rgb_data = torch.cat(rgb_data, dim=0)
                    freq_data = torch.cat(freq_data, dim=0)
                    label = torch.cat([label, label], dim=0)

                rgb_data = rgb_data.to(self.device)
                freq_data = freq_data.to(self.device)
                label = label.to(self.device)
                N = label.size(0)

####################################--Start--##########################################
                # Fix: Unwrap module for manual block invocation if DataParallel was applied
                model = self.model.module if hasattr(self.model, "module") else self.model

                # RGB-only forward pass — mirrors train_epoch exactly (no RFAM cross-attention)
                U1_low = model.block_1(rgb_data)
                x1 = U1_low

                U1_mid, mid_feature = model.block_2(x1)
                x1 = U1_mid

                U1_high = model.block_3(x1)
                x1 = U1_high

                # Fuse Features
                U_low = U1_low
                U_mid = U1_mid
                U_high = U1_high

                output_size = U_high.shape[-1]

                U_low_resized = F.interpolate(U_low, size=(output_size, output_size), mode='bicubic', align_corners=False)
                U_mid_resized = F.interpolate(U_mid, size=(output_size, output_size), mode='bicubic', align_corners=False)

                feature = torch.cat((U_low_resized, U_mid_resized, U_high), 1)

                feature, output = model.block_4(feature)
####################################--End--##########################################
                mid_feature_norm.update(torch.mean(torch.sqrt(torch.sum(mid_feature*mid_feature, dim=1))).item(), N)
                feature_norm.update(torch.mean(torch.sqrt(torch.sum(feature*feature, dim=1))).item(), N)
                loss = self.loss_fn(output, label)

                val_loss.update(loss.item(), N)
                output = output.data.cpu().numpy()
                label = label.data.cpu().numpy()
                outputs.append(output)
                labels.append(label)

        outputs = np.concatenate(outputs)
        labels = np.concatenate(labels)

        acc, auc, tdr = evaluate(outputs, labels)
        elapsed = (time.time() - start_time) / 60
        msg = '[{}][test][epoch {}], [loss {:.5f}], [acc {:.5f}], [auc {:.5f}],[time {:.1f}], [tdr {}], [feature norm {}]'.format(
            self.exp_name, epoch, val_loss.avg, acc, auc, elapsed, tdr, feature_norm.avg)
        log_print(msg)

        # MLflow: log test metrics at end of epoch
        mlflow.log_metrics({
            "test/loss":             val_loss.avg,
            "test/acc":              acc,
            "test/auc":              auc,
            "test/feature_norm":     feature_norm.avg,
            "test/mid_feature_norm": mid_feature_norm.avg,
            "test/epoch_time_min":   elapsed,
        }, step=epoch)

        # Fix: Correct early stop condition so it doesn't instantly exit.
        if self.best_record['acc'] > acc and (epoch - self.best_record['epoch']) >= 5:
            log_print("early stop, current epoch:{}, best record:{}".format(epoch, self.best_record))

        # Save checkpoint.
        # Fix: Ensure you aren't resetting the tracked 'best record' just because you saved the file at an interval
        is_best = self.best_record['acc'] < acc or self.best_record['auc'] < auc
        if is_best or (epoch + 1) % 1 == 0:
            log_print('Saving..')
            if hasattr(self.model, 'module'):
                state_dict = self.model.module.state_dict()
            else:
                state_dict = self.model.state_dict()

            if is_best:
                self.best_record = {'acc': max(self.best_record['acc'], acc), 'auc': max(self.best_record['auc'], auc), 'epoch': epoch}
                mlflow.log_metrics({
                    "best/acc":   self.best_record['acc'],
                    "best/auc":   self.best_record['auc'],
                    "best/epoch": float(self.best_record['epoch']),
                }, step=epoch)

            state = {
                'model':     state_dict,
                'rfam_low':  self.rfam_low.state_dict(),
                'rfam_mid':  self.rfam_mid.state_dict(),
                'rfam_high': self.rfam_high.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'acc':       self.best_record['acc'],
                'auc':       self.best_record['auc'],
                'epoch':     self.best_record['epoch'],
            }
            ckpt_path = '{}/epoch_{}_acc_{:.3f}_auc_{:.3f}.pth'.format(self.save_dir, epoch, acc*100, auc*100)
            torch.save(state, ckpt_path)
            if is_best:
                mlflow.log_artifact(ckpt_path, artifact_path="checkpoints")