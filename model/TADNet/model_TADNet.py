
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import SFEE

def fuse_attention_probabilities(x1, x2):
    w = x1 * x2
    w_sum = x1 * x2 + (1. - x1) * (1. - x2)
    return w / (w_sum + 1e-6)

class CFM(nn.Module):
    def __init__(self, in_spatial_low, in_spatial_high, in_prior):
        super(CFM, self).__init__()
        self.web_l1 = nn.Sequential(
            nn.Conv2d(in_spatial_low, in_spatial_low // 16, 1),
            nn.Conv2d(in_spatial_low // 16, 1, 1, padding=0),
            nn.Sigmoid()
        )

        self.web_l2 = nn.Sequential(
            nn.Conv2d(in_spatial_low, in_spatial_low // 16, 1),
            nn.Conv2d(in_spatial_low // 16, 1, 1, padding=0),
            nn.Sigmoid()
        )
        self.spatial_weight_fusion = nn.Sequential(
            nn.Conv2d(3, 1, 1, padding=0),
            nn.Sigmoid())

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_projection = nn.Sequential(
            nn.Conv2d(in_spatial_low, in_prior, 1, padding=0),
        )
        self.sig = nn.Sigmoid()

        self.output_projection = nn.Sequential(
            nn.Conv2d(in_spatial_low, in_prior, 1),
            nn.BatchNorm2d(in_prior),
            nn.ReLU()
        )
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(2 * in_spatial_low, in_spatial_low, 1),
            nn.BatchNorm2d(in_spatial_low),
            nn.ReLU()
        )

    def forward(self, x_spatial_low, x_spatial_high):

        x_low_map = self.web_l1(x_spatial_low)
        x_high_map = self.web_l2(x_spatial_high)
        spatial_attention_map = self.spatial_weight_fusion(
            torch.cat([x_low_map, x_high_map, fuse_attention_probabilities(x_low_map, x_high_map)], 1))

        x_spatial_low = self.feature_fusion(torch.cat((x_spatial_low, x_spatial_high), 1)) * spatial_attention_map

        channel_attention = self.sig(
            self.channel_projection(self.avg_pool(x_spatial_low)) + self.channel_projection(self.max_pool(x_spatial_low)))

        out = self.output_projection(x_spatial_low) * channel_attention

        return out

class FEM(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.level2_projection = nn.Sequential(
            nn.Conv2d(c2, c1, 1),
            nn.BatchNorm2d(c1),
            nn.ReLU()
        )
        self.web = nn.Sequential(
            nn.Conv2d(c1 * 2, c1 // 16, 3, padding=1),
            nn.Conv2d(c1 // 16, 1, 1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, l1, l2):
        l2_feat = self.level2_projection(l2)
        l2_resized = F.interpolate(l2_feat, scale_factor=2, mode='bilinear')

        att_input = torch.cat([l2_resized, l1], dim=1)
        att_map = self.web(att_input)

        enhanced_f1 = l1 * att_map + l1
        return enhanced_f1, l2_resized

class TADNet(nn.Module):
    def __init__(self, mode="train", low_resolution_mode=False):
        super(TADNet, self).__init__()
        self.mode = mode
        self.low_resolution_mode = low_resolution_mode
        self.deep_supervision = True

        self.backbone_channels = [32, 64, 128, 256]
        self.fem = FEM(self.backbone_channels[0], self.backbone_channels[1])
        self.cfm = CFM(self.backbone_channels[0], self.backbone_channels[1], self.backbone_channels[0])
        self.legacy_head_projection = nn.Conv2d(self.backbone_channels[0], self.backbone_channels[0] // 2, 1)
        if not low_resolution_mode:
            self.prediction_head = nn.Sequential(
                nn.Conv2d(self.backbone_channels[0], self.backbone_channels[0] // 4, 3, 1, 1),
                nn.Upsample(scale_factor=2, mode='bilinear'),
                nn.Conv2d(self.backbone_channels[0] // 4, 1, 1)
            )
            self.aux_head_l1 = nn.Sequential(
                nn.Conv2d(self.backbone_channels[0], 1, kernel_size=1),
                nn.Upsample(scale_factor=2)
            )
            self.aux_head_l2 = nn.Sequential(
                nn.Conv2d(self.backbone_channels[1], 1, kernel_size=1),
                nn.Upsample(scale_factor=4)
            )
        else:
            # NUDT-SIRST step 3/3: no upsampling for main/Level-1 heads;
            # Level-2 auxiliary prediction is upsampled by 2 instead of 4.
            self.prediction_head = nn.Sequential(
                nn.Conv2d(self.backbone_channels[0], self.backbone_channels[0] // 4, 3, 1, 1),
                nn.Conv2d(self.backbone_channels[0] // 4, 1, 1),
            )
            self.aux_head_l1 = nn.Sequential(nn.Conv2d(self.backbone_channels[0], 1, 1))
            self.aux_head_l2 = nn.Sequential(
                nn.Conv2d(self.backbone_channels[1], 1, 1), nn.Upsample(scale_factor=2),
            )

        self.sfee = SFEE(layers=[2, 2, 2, 2], low_resolution_mode=low_resolution_mode)

    def forward(self, x):
        x = self.sfee(x)
        x1, x2, x3, x4 = x
        o1, o2 = self.fem(x1, x2)
        o1 = self.cfm(o1, o2)
        x0 = self.prediction_head(o1)
        out = torch.sigmoid(x0)

        if self.deep_supervision:
            output1 = self.aux_head_l1(x1).sigmoid()
            output2 = self.aux_head_l2(x2).sigmoid()
            return [out, output1, output2]
        else:
            return out
