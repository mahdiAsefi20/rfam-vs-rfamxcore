from transform import TwoTransform, get_augs
from torch.utils.data import DataLoader
import torch
from datasets.ff import FFpp
import albumentations as A


train_augs = get_augs(name="DFDC_selim",norm="mahdi",size=299)
train_augs = TwoTransform(train_augs)

root = '/mnt/d/Datasets/FF_nys_prep_with_mask'

train_dataset = FFpp(root,"train",train_augs,num_classes=2,quality="c23")


    
trainloader = DataLoader(train_dataset,
    batch_size = 2,
    shuffle = True,
    num_workers = 0
)

for batch_idx,(data,freq,label) in enumerate(trainloader): 
    if type(data) is list:
        data = torch.cat(data,dim=0)
        freq = torch.cat(freq,dim=0)
        label = torch.cat([label,label],dim=0)
    
    print(data.min().item(), data.max().item())
    print(freq.min().item(), freq.max().item())
    print("-"*20)
