import torch
import torch.nn as nn
import torch.nn.functional as F

BatchNorm2d = nn.BatchNorm2d
bn_mom = 0.1

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = BatchNorm2d(planes, momentum=bn_mom)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual

        if self.no_relu:
            return out
        else:
            return self.relu(out)

class MSPP(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes):
        super(MSPP, self).__init__()
        self.scale1 = nn.Sequential(nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale2 = nn.Sequential(nn.AvgPool2d(kernel_size=9, stride=4, padding=4),
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale3 = nn.Sequential(nn.AvgPool2d(kernel_size=17, stride=8, padding=8),
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale4 = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale0 = nn.Sequential(
            BatchNorm2d(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
        )
        self.process1 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process2 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process3 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process4 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.compression = nn.Sequential(
            BatchNorm2d(branch_planes * 5, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes * 5, outplanes, kernel_size=1, bias=False),
        )
        self.shortcut = nn.Sequential(
            BatchNorm2d(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, outplanes, kernel_size=1, bias=False),
        )

    def forward(self, x):
        width = x.shape[-1]
        height = x.shape[-2]
        x_list = []

        x_list.append(self.scale0(x))
        x_list.append(self.process1((F.interpolate(self.scale1(x),
                                                   size=[height, width],
                                                   mode='bilinear') + x_list[0])))
        x_list.append((self.process2((F.interpolate(self.scale2(x),
                                                    size=[height, width],
                                                    mode='bilinear') + x_list[1]))))
        x_list.append(self.process3((F.interpolate(self.scale3(x),
                                                   size=[height, width],
                                                   mode='bilinear') + x_list[2])))
        x_list.append(self.process4((F.interpolate(self.scale4(x),
                                                   size=[height, width],
                                                   mode='bilinear') + x_list[3])))

        out = self.compression(torch.cat(x_list, 1)) + self.shortcut(x)
        return out

class AuxiliarySegmentationHead(nn.Module):

    def __init__(self, inplanes, interplanes, outplanes, scale_factor=None):
        super(AuxiliarySegmentationHead, self).__init__()
        self.bn1 = BatchNorm2d(inplanes, momentum=bn_mom)
        self.conv1 = nn.Conv2d(inplanes, interplanes, kernel_size=3, padding=1, bias=False)
        self.bn2 = BatchNorm2d(interplanes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(interplanes, outplanes, kernel_size=1, padding=0, bias=True)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(x)))

        if self.scale_factor is not None:
            height = x.shape[-2] * self.scale_factor
            width = x.shape[-1] * self.scale_factor
            out = F.interpolate(out,
                                size=[height, width],
                                mode='bilinear')

        return out

class FAB(nn.Module):
    def __init__(self, channels):
        super(FAB, self).__init__()

        self.conv3 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)

        self.relu3 = nn.ReLU(inplace=True)
        self.relu1 = nn.ReLU(inplace=True)

    def forward(self, x):
        x3 = self.conv3(x)
        x3 = self.relu3(x3)
        x1 = self.conv1(x)
        x1 = self.relu1(x1)
        out = x3 + x1
        return out

class SFEE(nn.Module):
    def __init__(self, block=BasicBlock, layers=[2, 2, 2, 2], num_classes=1, planes=16, spp_planes=128, head_planes=128, augment=False, low_resolution_mode=False):
        super(SFEE, self).__init__()

        channels = [32, 64, 128, 256]

        highres_planes = planes * 8

        self.augment = augment
        self.low_resolution_mode = low_resolution_mode

        self.stem = nn.Sequential(
            nn.Conv2d(1, planes, kernel_size=3, stride=1, padding=1),
            BatchNorm2d(planes, momentum=bn_mom),
            nn.ReLU(),
        )

        self.relu = nn.ReLU(inplace=False)

        # NUDT-SIRST step 1/3: preserve Level-1 resolution (stride=1).
        level1_stride = 1 if low_resolution_mode else 2
        self.resblock1 = self._make_layer(block, planes, channels[0], layers[0], stride=level1_stride)
        self.resblock2 = self._make_layer(block, channels[0], channels[1], layers[1], stride=2)
        self.resblock3 = self._make_layer(block, channels[1], channels[2], layers[2], stride=2)
        self.resblock4 = self._make_layer(block, channels[2], channels[3], layers[3], stride=2)

        self.fab3 = FAB(channels=channels[2])
        self.fab4 = FAB(channels=channels[3])
        self.fab3_steps = nn.ModuleList([self.fab3 for i in range(2)])
        self.fab4_steps = nn.ModuleList([self.fab4 for i in range(1)])

        self.semantic_projection3 = nn.Sequential(
            nn.Conv2d(channels[2], channels[1], kernel_size=1, bias=False),
            BatchNorm2d(channels[1], momentum=bn_mom),
        )

        self.semantic_projection4 = nn.Sequential(
            nn.Conv2d(channels[3], channels[1], kernel_size=1, bias=False),
            BatchNorm2d(channels[1], momentum=bn_mom),
        )

        self.spatial_downsample3 = nn.Sequential(
            nn.Conv2d(channels[1], channels[2], kernel_size=3, stride=2, padding=1, bias=False),
            BatchNorm2d(channels[2], momentum=bn_mom),
        )

        self.spatial_downsample4 = nn.Sequential(
            nn.Conv2d(channels[1], channels[2], kernel_size=3, stride=2, padding=1, bias=False),
            BatchNorm2d(channels[2], momentum=bn_mom),
            nn.ReLU(),
            nn.Conv2d(channels[2], channels[3], kernel_size=3, stride=2, padding=1, bias=False),
            BatchNorm2d(channels[3], momentum=bn_mom),
        )

        self.tab_web3 = nn.Sequential(
            nn.Conv2d(channels[1], channels[0] // 16, 3, stride=1,padding=1),
            nn.Conv2d(channels[0] // 16, 1, 1, padding=0),
            nn.Sigmoid()
        )

        self.tab_web4 = nn.Sequential(
            nn.Conv2d(channels[1], channels[0] // 16, 3, stride=1,padding=1),
            nn.Conv2d(channels[0] // 16, 1, 1, padding=0),
            nn.Sigmoid()
        )
        self.spatial_projection = nn.Sequential(
            nn.Conv2d(channels[1], channels[1], 1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU()
            )

        self.semantic_fusion3 = nn.Sequential(
            nn.Conv2d(channels[2], channels[2], 1),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU()
            )
        self.semantic_fusion4 = nn.Sequential(
            nn.Conv2d(channels[3], channels[3], 1),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU()
            )

        self.mspp = MSPP(channels[3], spp_planes, channels[1])

        self.level2_fusion = nn.Conv2d(channels[1] * 2, channels[1], kernel_size=3, stride=1, padding=1, bias=False)

        if self.augment:
            self.seghead_extra = AuxiliarySegmentationHead(highres_planes, head_planes, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion,
                          kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=bn_mom),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            if i == (blocks - 1):
                layers.append(block(inplanes, planes, stride=1, no_relu=True))
            else:
                layers.append(block(inplanes, planes, stride=1, no_relu=False))

        return nn.Sequential(*layers)

    def forward(self, x):

        # NUDT-SIRST step 2/3: the spatial branch stays at half input resolution.
        spatial_divisor = 2 if self.low_resolution_mode else 4
        width_output = x.shape[-1] // spatial_divisor
        height_output = x.shape[-2] // spatial_divisor

        layers = []

        x = self.stem(x)

        x = self.resblock1(x)
        layers.append(x)

        x = self.resblock2(self.relu(x))
        layers.append(x)

        x = self.resblock3(self.relu(x))
        layers.append(x)

        # TAB at Level 3: semantic-to-spatial attention and spatial feedback.
        x_r = F.interpolate(
            self.semantic_projection3(self.relu(layers[2])),
            size=[height_output, width_output],
            mode='bilinear')
        att_1 = self.tab_web3(x_r)
        x_ = att_1 * layers[1]
        x_ = self.spatial_projection(x_)

        featur_3 = self.spatial_downsample3(x_)
        for i in range(2):
            featur_3 = self.fab3_steps[i](featur_3)
        x_r = x_ + x_r
        x_r_2 = self.spatial_projection(x_r)
        layers[2] = self.semantic_fusion3(featur_3 + layers[2])

        x = self.resblock4(layers[2])
        layers.append(x)

        x_r = F.interpolate(
            self.semantic_projection4(self.relu(layers[3])),
            size=[height_output, width_output],
            mode='bilinear')

        # TAB at Level 4, using the spatial representation refined above.
        att_2 = self.tab_web4(x_r)
        x_ = att_2 * x_r_2
        x_ = self.spatial_projection(x_)
        featur_4 = self.spatial_downsample4(x_)
        for i in range(1):
            featur_4 = self.fab4_steps[i](featur_4)
        x_r = x_r + x_
        x_r_3 = self.spatial_projection(x_r)
        layers[3] = self.semantic_fusion4(layers[3] + featur_4)

        x = x_r_3 + F.interpolate(
            self.mspp(layers[3]),
            size=[height_output, width_output],
            mode='bilinear')

        x = torch.cat([x, layers[1]], dim=1)
        layers[1] = self.level2_fusion(x)

        return layers
