"""Mild training-only appearance changes; bounding boxes stay geometrically unchanged."""
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

class AppearanceDataset(Dataset):
    def __init__(self,base,probability=.65):
        self.base=base;self.probability=probability
        self.annotations=base.annotations;self.samples=base.samples;self.signature=base.signature
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        image,target=self.base[index]
        if torch.rand(())<self.probability:
            # Exposure/contrast variation without generating artificial smoke or changing labels.
            brightness=float(torch.empty(()).uniform_(.8,1.2))
            contrast=float(torch.empty(()).uniform_(.8,1.2))
            saturation=float(torch.empty(()).uniform_(.85,1.15))
            for which in torch.randperm(3).tolist():
                image=(F.adjust_brightness(image,brightness) if which==0 else
                       F.adjust_contrast(image,contrast) if which==1 else F.adjust_saturation(image,saturation))
        return image.clamp(0,1),target
