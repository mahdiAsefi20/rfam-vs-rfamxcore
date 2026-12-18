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
from multiscale_patch_similarity_module import MPSM
from rgb_frequency_attention_module import RFAM
from frequency_aware_cue import frequency_aware_cue


class Inference(object):
    def __init__(self,
        subset_name=None,
        output_data_path=None,
        data_loader=None,
        model=None,
        mpsm=None,
        rfam_low=None,
        rfam_mid=None,
        rfam_high=None):
        self.subset_name=subset_name
        self.output_data_path=output_data_path
        self.data_loader=data_loader
        self.model=model
        self.mpsm=mpsm
        self.rfam_low=rfam_low
        self.rfam_mid=rfam_mid
        self.rfam_high=rfam_high
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        self.rfam_low = self.rfam_low.to(self.device)
        self.rfam_mid = self.rfam_mid.to(self.device)
        self.rfam_high = self.rfam_high.to(self.device)

        self.transforms = transforms.Compose([
            transforms.Resize(size=299),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                self.model = torch.nn.DataParallel(self.model)
    
    
    # def data_loader(self):
    #     for image_path in os.listdir(self.data_path):
    #         image = Image.open(os.path.join(self.data_path,image_path)).convert('RGB')
    #         image = self.transforms(image)
    #         freq_image = frequency_aware_cue(image, 0.33)   
    #         yield image, freq_image, image_path, None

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
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        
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
        model_name = model_path.split("/")[4]
        for module in self.model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.train()
        

        outputs = []
        labels = []
        with torch.no_grad():
            for batch_idx,(rgb_image, freq_image ,label, similarity_map, img_path) in tqdm(enumerate(self.data_loader),total=len(self.data_loader)):
                rgb_image = rgb_image.to(device)
                freq_image = freq_image.to(device)
                label = label.to(self.device)
                N = label.size(0)
                # rgb_image = rgb_image.unsqueeze(0)
                # freq_image = freq_image.unsqueeze(0)
            # Forward pass through the model
                U1_low = self.model.block_1(rgb_image)
                U2_low = self.model.block_1(freq_image)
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

                outputs_list = [(U1_low, A1_low), (U2_low, A2_low), 
                                (U1_mid, A1_mid), (U2_mid, A2_mid),
                                (U1_high, A1_high), (U2_high, A2_high)]

                # outputs_list = [U1_low, U1_mid, U1_high]

                predicted_similarity_vis = self.mpsm.similarity_map(outputs_list)
                predicted_similarity = predicted_similarity_vis.to(device)
                predicted_label = self.model.block_4(predicted_similarity)
                label = label.to(torch.long)
                N = label.size(0)
                # Convert to numpy for easier handling
                predicted_label = predicted_label.cpu().numpy()
                label = label.data.cpu().numpy()

                outputs.append(predicted_label)
                labels.append(label)

                predicted_similarity = predicted_similarity.cpu().numpy()

                soft_output = softmax(predicted_label)
                preds_idx = np.argmax(soft_output,axis=1)
                batch_size = predicted_similarity_vis.shape[0]
                for idx in range(batch_size):
                    pred_idx = preds_idx[idx]
                    predicted_class = "real" if pred_idx == 0 else "fake"
                    heatmap = predicted_similarity_vis[idx].detach().cpu().numpy()  # (k^2, k^2)
                    plt.figure()
                    plt.imshow(heatmap, cmap='viridis')
                    plt.colorbar()
                    plt.axis('off')

                    if img_path[idx].split("/")[2] is not "original":
                        plt.savefig(f'{self.output_data_path}/{model_name.split("_")[0]}/{img_path[idx].split("/")[6]}_{img_path[idx].split("/")[-1].split(".")[0]}_{predicted_class}.png', bbox_inches='tight', dpi=300)
                    plt.close()  # Save as PNG
                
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
