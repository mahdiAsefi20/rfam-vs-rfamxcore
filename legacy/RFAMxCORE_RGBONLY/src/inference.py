from cgi import test
import json
import numpy as np
import torch
import os, time
from torchvision import transforms
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
from utils import AverageMeter, evaluate, EmptyWith, log_print, softmax
from xception import xception
from rgb_frequency_attention_module import RFAM
from frequency_aware_cue import frequency_aware_cue
import torch.nn.functional as F


class Inference(object):
    def __init__(self,
        subset_name=None,
        output_data_path=None,
        data_loader=None,
        model=None,
        loss_fn=None,
        rfam_low=None,
        rfam_mid=None,
        rfam_high=None):
        self.subset_name=subset_name
        self.output_data_path=output_data_path
        self.data_loader=data_loader
        self.model=model
        self.rfam_low=rfam_low
        self.rfam_mid=rfam_mid
        self.rfam_high=rfam_high
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loss_fn = loss_fn

        self.rfam_low = self.rfam_low.to(self.device)
        self.rfam_mid = self.rfam_mid.to(self.device)
        self.rfam_high = self.rfam_high.to(self.device)

        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                self.model = torch.nn.DataParallel(self.model)
    
    
    def load_and_inference(self, model_path=r"./ckpt/RFAM_NEW_Models/NT_epoch_10_acc_80.084_auc_87.849.pth",device="cuda"):
        """
        Load a saved model and perform inference on input images.
        
        Args:
            model_path (str): Path to the saved model checkpoint
            rgb_image (torch.Tensor): RGB input image tensor
            freq_image (torch.Tensor): Frequency input image tensor
            device (torch.device, optional): Device to run inference on. If None, uses CUDA if available
            
        Returns:
            tuple: (predicted_label, predicted_similarity)
                - predicted_label: Model's classification output
                - predicted_similarity: Similarity map prediction
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        # Load checkpoint
        model_path_2 = r"/home/mahdi/Ubuntu_Projects/RFAM/ckpt/RFAM_NEW_Models/Modified-DEFUALT/DF_epoch_23_acc_95.971_auc_98.462.pth"
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        # checkpoint_2 = torch.load(model_path_2, map_location=device, weights_only=False)
        
        # Load state dicts
        self.model.load_state_dict(checkpoint['model'])
        self.rfam_low.load_state_dict(checkpoint['rfam_low'])
        self.rfam_mid.load_state_dict(checkpoint['rfam_mid'])
        self.rfam_high.load_state_dict(checkpoint['rfam_high'])
        
        # Move models to device
        self.model = self.model.to(device)
        self.rfam_low = self.rfam_low.to(device)
        self.rfam_mid = self.rfam_mid.to(device)
        self.rfam_high = self.rfam_high.to(device)
        
        # Set to eval mode
        self.model.eval()
        self.rfam_low.eval()
        self.rfam_mid.eval()
        self.rfam_high.eval()
        model_name = model_path.split("/")[-1]
        for module in self.model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.train()
        
        val_loss = AverageMeter()
        feature_norm = AverageMeter()
        outputs = []
        labels = []
        predictions = []
        names = []
        with torch.no_grad():
            for batch_idx,(rgb_data,freq_data,label, path) in tqdm(enumerate(self.data_loader),total=len(self.data_loader)):
                rgb_data = rgb_data.to(self.device)
                freq_data = freq_data.to(self.device)
                label = label.to(self.device)
                N = label.size(0)
                ####################################--Start--##########################################
                # RFAM Forward
                U1_low = self.model.block_1(rgb_data)
                U2_low = self.model.block_1(freq_data)
                A1_low, A2_low = self.rfam_low(U1_low, U2_low)
                x1 = U1_low * A1_low
                x2 = U2_low * A2_low

                U1_mid = self.model.block_2(x1)
                U2_mid = self.model.block_2(x2)
                A1_mid, A2_mid = self.rfam_mid(U1_mid, U2_mid)
                x1 = U1_mid * A1_mid
                x2 = U2_mid * A2_mid

                U1_high = self.model.block_3(x1)
                U2_high = self.model.block_3(x2)
                A1_high, A2_high = self.rfam_high(U1_high, U2_high)
                x1 = U1_high * A1_high
                x2 = U2_high * A2_high

                # Fuse Features
                U_low = (U1_low * A1_low) + (U2_low * A2_low)
                U_mid = (U1_mid * A1_mid) + (U2_mid * A2_mid)
                U_high = (U1_high * A1_high) + (U2_high * A2_high)


                output_size = U_high.shape[-1]
                
                U_low_resized = F.interpolate(U_low, size=(output_size, output_size), mode='bicubic', align_corners=False)
                U_mid_resized = F.interpolate(U_mid, size=(output_size, output_size), mode='bicubic', align_corners=False)

                feature = torch.cat((U_low_resized, U_mid_resized, U_high), 1)


                feature, output_1 = self.model.block_4(feature)
####################################--End--##########################################
                feature_norm.update(torch.mean(torch.sqrt(torch.sum(feature*feature,dim=1))).item(),N)
                loss = self.loss_fn(output_1,label)

                val_loss.update(loss.item(), N)
                output = output_1.data.cpu().numpy()

                label = label.data.cpu().numpy()
                outputs.append(output)
                labels.append(label)
                prob = torch.softmax(output_1, 1)[0, 1].item()
                names.append(path[0].split("/")[-1])
                predictions.append(prob)
        paired = list(zip(names, predictions))
        print(paired)
        paired_sorted = sorted(paired, key=lambda x: x[0])
        with open("submission.txt", 'w') as f:
            for n, p in paired_sorted:
                f.write(f"{p:.6f}\n")
        outputs = np.concatenate(outputs)
        labels = np.concatenate(labels)
        acc, auc, tdr = evaluate(outputs,labels)
        test_metrics = {
            "test_acc": acc,
            "test_auc": auc,
            "test_tdr": tdr
            
        }
        with open(f'{self.output_data_path}/{model_name.split("_")[0]}/model_{model_name.split("_")[0]}_test_on_{self.subset_name}.json', "w", encoding="utf-8") as f:
        # 3. Use json.dump() to write the dictionary to the file
            json.dump(test_metrics, f, indent=4)
