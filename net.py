from math import sqrt
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from utils import *
import os
from loss import *
from model import *
from skimage.feature.tests.test_orb import img
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

class Net(nn.Module):
    def __init__(self, model_name, mode,  dataset_name=None):
        super(Net, self).__init__()
        self.model_name = model_name
        self.loss2 = SLSIoULoss()
        self.cal_loss = SoftIoULoss()
        
        if model_name == "TADNet":
            # 256 x 256 datasets use the low-resolution configuration.
            low_resolution_mode = dataset_name in ('NUDT-SIRST', 'NUAA-SIRST')
            if mode == 'train':
                self.model = TADNet(mode='train', low_resolution_mode=low_resolution_mode)
            else:
                self.model = TADNet(mode='test', low_resolution_mode=low_resolution_mode)
        
    def forward(self, img):  
        return self.model(img)

    def loss(self, pred, gt_mask):   
        loss = self.cal_loss(pred, gt_mask)
        return loss
