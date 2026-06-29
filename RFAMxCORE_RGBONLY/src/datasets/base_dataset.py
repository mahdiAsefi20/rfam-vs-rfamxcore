from torch.utils.data import Dataset
from PIL import Image 
import numpy as np
import torch
from frequency_aware_cue import frequency_aware_cue
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2



def normalizer(inputs, mean, std):
    normalize = A.Compose([A.Normalize(mean=tuple(mean),std=tuple(std)),ToTensorV2()])

    if type(inputs) is not list:
        i=np.array(inputs)
        norm_i = normalize(image=i)['image']
        return norm_i

    normalized = []
    
    for i in inputs:
        norm_i = normalize(image=i)['image']
        normalized.append(norm_i)
    return normalized

def normalize_tensor(ts):
    normalized = []
    # convert to tensor if it's still numpy
    for t in ts:
        if isinstance(t, np.ndarray):
            t = torch.from_numpy(t).permute(2, 0, 1)  # HWC → CHW
        # standardize to zero mean and unit variance per image
        t = (t - t.mean()) / (t.std() + 1e-8)
        # optionally clip extreme values
        t = torch.clamp(t, -3, 3)
        normalized.append(t)

    return normalized


class BaseDataset(Dataset):
    def __init__(self, root, transform=None, num_classes=2, alpha=0.33, filter="high_pass"):
        super(BaseDataset,self).__init__()
        self.root = root
        self.transform = transform
        self.num_classes = num_classes
        self.alpha = alpha
        self.filter = filter
        assert transform is not None, "transform is None"

    def __getitem__(self,idx):
        img_path = self.imgs[idx][0]
        label = self.imgs[idx][1]

        image = Image.open(img_path).convert('RGB')
        # When We have consistency loss the output is a list of images
        image = self.transform(image)
        freq = frequency_aware_cue(image, self.alpha, self.filter)
        mean=[0.5, 0.5, 0.5]
        std=[0.5, 0.5, 0.5]
        norm_image = normalizer(image, mean, std)
        norm_freq = normalizer(freq, mean, std)

        return norm_image, norm_freq, label

    def __len__(self):
        return len(self.imgs)