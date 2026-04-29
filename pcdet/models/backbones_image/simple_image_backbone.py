import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleImageBackbone(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = model_cfg
        
        self.input_channels = model_cfg.get('INPUT_CHANNELS', 3)
        self.output_channels = model_cfg.get('OUTPUT_CHANNELS', 256)
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(self.input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, self.output_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.output_channels),
            nn.ReLU(inplace=True)
        )
        
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, batch_dict):
        images = batch_dict.get('images', None)
        
        if images is None:
            batch_dict['image_features'] = None
            return batch_dict
        
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images).float()
            if images.dim() == 3:
                images = images.unsqueeze(0)
            if images.shape[-1] == 3:
                images = images.permute(0, 3, 1, 2)
        
        if images.dim() == 5:
            B, N, C, H, W = images.shape
            images = images.view(B * N, C, H, W)
        
        x = self.conv1(images)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        batch_dict['image_features'] = x
        batch_dict['image_feature_size'] = x.shape[2:]
        
        return batch_dict


import numpy as np
