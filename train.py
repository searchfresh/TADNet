import argparse
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

parser = argparse.ArgumentParser(description="PyTorch BasicIRSTD train")

# =======================================model=========================================
parser.add_argument("--model_names", default=["TADNet"], type=list,
                    help="model_name: TADNet, ACM, ALCNet, ISTDU-Net, ISNet, FC3Net, DNANet, RDIAN, MTUNet, MSHNet, RPCANet, SCTransNet, L2SKNet, DRPCANet, HDNet")

# =======================================datasets============================
parser.add_argument("--dataset_names", default=['IRSTD-1K'], type=list,
                    help="dataset_name: 'NPU-SIRST','NUAA-SIRST', 'NUDT-SIRST', 'IRSTD-1K'")
parser.add_argument("--img_norm_cfg", default=None, type=dict,
                    help="specific a img_norm_cfg, default=None (using img_norm_cfg values of each dataset)")
parser.add_argument("--dataset_dir", default='./datasets', type=str, help="train_dataset_dir")

# =====================================batchSize===========================================
parser.add_argument("--batchSize", type=int, default=8*2, help="Training batch sizse")
parser.add_argument("--patchSize", type=int, default=512, help="Training patch size")
parser.add_argument("--save", default='./log', type=str, help="Save path of checkpoints")
parser.add_argument("--resume", default=None, type=list, help="Resume from exisiting checkpoints (default: None)")

# ======================================Epoch==============================================
parser.add_argument("--nEpochs", type=int, default=800, help="Number of epochs")
#=======================================optimizer==========================================
parser.add_argument("--optimizer_name", default='Adamw', type=str, help="Adagrad, Adam,Adamw,SGD")

parser.add_argument("--warm_epoch", default=5, type=int)
#==========================================lr=============================================
parser.add_argument("--optimizer_settings", default={'lr': 5e-4}, type=dict, help="optimizer settings")
parser.add_argument("--scheduler_name", default='MultiStepLR', type=str, help="scheduler name: MultiStepLR")
parser.add_argument("--scheduler_settings", default={'step': [200, 300], 'gamma': 0.1}, type=dict,help="scheduler settings")

# =======================================
parser.add_argument("--threads", type=int, default=5, help="Number of threads for data loader to use")
parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for test")
parser.add_argument("--seed", type=int, default=42, help="Threshold for test")
parser.add_argument("--savemodel", type=str, default=True, help="Save model for best miou")
parser.add_argument("--deep_supervision", type=str, default=True, help="DSV (default: None)")
parser.add_argument("--gpu_id", type=str, default='1', help="GPU ID to use")

global opt

opt = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id

import time
from torch.autograd import Variable
from torch.utils.data import DataLoader
from net import Net
from dataset import *
import matplotlib.pyplot as plt
from metrics import *
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from torchstat import stat   
from torchsummary import summary  
import torch.nn.functional as F
import torchvision.utils as vutils
import cv2


seed_pytorch(opt.seed)
now = datetime.now()
formatted_date = now.strftime("%Y-%m-%d_%H_%M_%S")

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)

class Trainer(object):
    def __init__(self):

        train_set = TrainSetLoader(dataset_dir=opt.dataset_dir, dataset_name=opt.dataset_name, patch_size=opt.patchSize,
                                   img_norm_cfg=opt.img_norm_cfg)
        self.train_data = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchSize, shuffle=True, pin_memory=True)

        test_set = TestSetLoader(opt.dataset_dir, opt.dataset_name, opt.dataset_name, patch_size=opt.patchSize, img_norm_cfg=opt.img_norm_cfg)
        self.test_data = DataLoader(dataset=test_set, num_workers=0, batch_size=1, shuffle=False, pin_memory=True)

        self.net = Net(model_name=opt.model_name, mode='train', dataset_name=opt.dataset_name).cuda()

        self.epoch_state = 0
        self.total_loss_list = [0]
        self.total_loss_epoch = []
        self.best_miou = 0
        self.best_miou_epochs = 0
        self.best_info = (0, 0)
        self.down = nn.MaxPool2d(2, 2)
        if opt.resume:
            ckpt = torch.load(opt.resume[0])
            self.net.load_state_dict(ckpt['state_dict'], strict=True)
            self.epoch_state = ckpt['epoch']
            self.total_loss_list = ckpt['total_loss']
            print("已加载预训练权重: " + opt.resume[0])

        else:
            print("未加载预训练权重")

        # Default settings
        if opt.optimizer_name == 'SGD':
            opt.optimizer_settings = {'lr': 0.001*2}
            opt.scheduler_name = 'MultiStepLR'
            opt.scheduler_settings = {'epochs': 600, 'step': [150, 300, 600], 'gamma': 0.1}

        # DNANet, Adagrad, 0.05, 16, 1500
        # ISNet, Adagrad, 0.04, 8, 500
        # ACM, Nesterov AcceleratedGradient 0.05, 8, 300
        # ISTDU, Adam, 0.001, 8, 500
        # ALCNet, Adagrad, 0.1, 10, 400
        # RDIAN,
        # MSHNet, Adagrad, 0.05, 4
        # UNet, Adagrad, 0.05, 8,600

        if opt.optimizer_name == 'Adagrad':
            opt.optimizer_settings['lr'] = 0.05
            opt.scheduler_name = 'CosineAnnealingLR'
            opt.scheduler_settings['epochs'] = 800
            opt.scheduler_settings['min_lr'] = 1e-3

        if opt.optimizer_name == 'Adam':
            opt.optimizer_settings = {'lr': 0.001}
            opt.scheduler_name = 'CosineAnnealingLR'
            # opt.scheduler_settings = {'epochs': 1000, 'eta_min': 1e-5, 'last_epoch': -1}
            opt.scheduler_settings['epochs'] = 1000
            opt.scheduler_settings['min_lr'] = 1e-5

        if  opt.optimizer_name == 'Adamw':
            # ===========TADNet_start========
            opt.optimizer_settings['lr'] = 0.0002*2  # TADNet 编码器
            opt.scheduler_name = 'CosineAnnealingLR'
            opt.scheduler_settings['epochs'] = 800
            opt.scheduler_settings['min_lr'] = 1e-5
            # ===========TADNet_end========

        opt.nEpochs = opt.scheduler_settings['epochs']

        self.optimizer, self.scheduler = get_optimizer(self.net, opt.optimizer_name, opt.scheduler_name, opt.optimizer_settings, opt.scheduler_settings)

    def train(self):
        tag = False # MSHNet专用
        self.net.train()
        opt.f.write("优化器: %s\nbatchsize:%d\npatchsize:%d\n初始学习率: %f\n调度器: %s\n" % (
        opt.optimizer_name, opt.batchSize, opt.patchSize, opt.optimizer_settings['lr'], opt.scheduler_name))

        for idx_epoch in range(self.epoch_state, opt.nEpochs):
            tbar = tqdm(self.train_data, ncols=100)

            for idx_iter, (img, gt_mask) in enumerate(tbar):
                img, gt_mask = Variable(img).cuda(), Variable(gt_mask).cuda()

                if opt.deep_supervision == True:
                    preds = self.net.forward(img)
                    loss_main = self.net.loss(preds[0], gt_mask)
                    loss_l1 = 0.3 * self.net.loss(preds[1], gt_mask)
                    loss_l2 = 0.5 * self.net.loss(preds[2], gt_mask)
                    loss = (loss_main + loss_l1 + loss_l2)

                else:
                    pred = self.net.forward(img)

                    loss = self.net.loss(pred, gt_mask)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.total_loss_epoch.append(loss.item())  # 添加  1


                tbar.set_description("Epoch:%3d/%3d, lr:%f, total_loss:%f" % (
                idx_epoch + 1, opt.nEpochs, self.optimizer.param_groups[0]['lr'], self.total_loss_list[-1]))  # 添加 2
            self.scheduler.step()

            if (idx_epoch + 1) % 1 == 0:
                self.total_loss_list.append(float(np.array(self.total_loss_epoch).mean()))
                # print(time.ctime()[4:-5] + ' Epoch---%d/%d, total_loss---%f'
                #       % (idx_epoch + 1, opt.nEpochs, total_loss_list[-1]))
                opt.f.write(time.ctime()[4:-5] + ' lr---%f, Epoch---%d/%d, total_loss---%f\n'
                            % (self.optimizer.param_groups[0]['lr'], idx_epoch + 1, opt.nEpochs, self.total_loss_list[-1]))
                self.total_loss_epoch = []

            if (idx_epoch + 1) % 4 == 0:
                self.test(idx_epoch)

    def test(self, idx_epoch):
        # print("推理")
        tqdm.write("推理")

        self.net.eval()
        eval_mIoU = mIoU()
        eval_PD_FA = PD_FA()
        time_ = 0
        with torch.no_grad():
            tbar = tqdm(self.test_data, ncols=100)
            for idx_iter, (img, gt_mask, size, _) in enumerate(tbar):
                img = Variable(img).cuda()
                pred = self.net.forward(img)  # 其它

                if isinstance(pred, list):
                    pred = pred[0]
                elif isinstance(pred, tuple):
                    pred = pred[0]

                pred = pred[:, :, :size[0], :size[1]]
                # pred = pred[0][:, :, :size[0], :size[1]]
                gt_mask = gt_mask[:, :, :size[0], :size[1]]

                eval_mIoU.update((pred > opt.threshold).cpu(), gt_mask)
                eval_PD_FA.update((pred[0, 0, :, :] > opt.threshold).cpu(), gt_mask[0, 0, :, :], size)

            results1 = eval_mIoU.get()
            results2 = eval_PD_FA.get()
            temp_miou = results1[1]

        if temp_miou > self.best_miou:
            self.best_miou = temp_miou
            self.best_miou_epochs = idx_epoch + 1
            self.best_info = (self.best_miou, self.best_miou_epochs)
            if opt.savemodel:
                save_pth = opt.save + '/' + opt.dataset_name + '/' + opt.model_name + '_' + str(
                    idx_epoch + 1) + "_" + f"{temp_miou:.3}" + "_" + str(formatted_date) + '.pth'
                self.save_checkpoint({
                    'epoch': idx_epoch + 1,
                    'state_dict': self.net.state_dict(),
                    'total_loss': self.total_loss_list,
                }, save_pth)
                tqdm.write(f"权重已保存：{save_pth}")

        # print("pixAcc, mIoU:\t" + str(results1) + "\t best_miou, best_miou_epoch:" + str(self.best_info))
        # print("PD, FA:\t" + str(results2))

        tqdm.write("pixAcc, mIoU:\t" + str(results1) + "\t best_miou, best_miou_epoch:" + str(self.best_info))
        tqdm.write("PD, FA:\t" + str(results2))
        tqdm.write("\n")

        opt.f.write("pixAcc, mIoU:\t" + str(results1) + "best_miou, best_miou_epoch:" + str(self.best_info) + '\n')
        opt.f.write("PD, FA:\t" + str(results2) + '\n')
        opt.f.write('\n')

        self.net.train()


    def save_checkpoint(self, state, save_path):
        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        torch.save(state, save_path)
        return save_path

if __name__ == '__main__':
    for dataset_name in opt.dataset_names:
        opt.dataset_name = dataset_name
        for model_name in opt.model_names:
            opt.model_name = model_name
            if not os.path.exists(opt.save):
                os.makedirs(opt.save)
            print(opt.save + '/' + opt.dataset_name + '_' + opt.model_name + '_' + str(formatted_date) + '.txt')
            # opt.f = open(opt.save + '/' + opt.dataset_name + '_' + opt.model_name + '_' + (time.ctime()).replace(' ', '_').replace( ':', '_') + '.txt', 'w')
            opt.f = open(opt.save + '/' + opt.dataset_name + '_' + opt.model_name + '_' + str(formatted_date) + '.txt', 'w', encoding='utf-8')
            # print(f"模型:{opt.model_name}" + '\t' + f"数据集:{opt.dataset_name}")
            print(f"模型:{opt.model_name}" + '\t' + f"数据集:{opt.dataset_name}" + '\t' + f"patchsize:{opt.patchSize}" + '\t' + f"Batchsize:{opt.batchSize}") 
            print(f"优化器:{opt.optimizer_name}")
            # print(f"调度器:{opt.scheduler_name}")
            # print(f"初始学习率:{opt.optimizer_settings['lr']}")
            trainer = Trainer()
            trainer.train()
            print('\n')
            opt.f.close()
