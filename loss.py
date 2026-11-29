import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import *


class SLSIoULoss(nn.Module):
    def __init__(self):
        super(SLSIoULoss, self).__init__()

    def forward(self, pred, target, warm_epoch, epoch, with_shape=True):
        # pred = torch.sigmoid(pred_log)

        smooth = 0.0

        intersection = pred * target

        intersection_sum = torch.sum(intersection, dim=(1, 2, 3))
        pred_sum = torch.sum(pred, dim=(1, 2, 3))
        target_sum = torch.sum(target, dim=(1, 2, 3))

        dis = torch.pow((pred_sum - target_sum) / 2, 2)

        alpha = (torch.min(pred_sum, target_sum) + dis + smooth) / (torch.max(pred_sum, target_sum) + dis + smooth)

        loss = (intersection_sum + smooth) / \
               (pred_sum + target_sum - intersection_sum + smooth)
        lloss = LLoss(pred, target)

        if epoch > warm_epoch:
            siou_loss = alpha * loss
            if with_shape:
                # loss = 1 - siou_loss.mean()
                loss = 1 - siou_loss.mean() + lloss
            else:
                loss = 1 - siou_loss.mean()
        else:
            loss = (1 - loss.mean())
        return loss

def LLoss(pred, target):
    loss = torch.tensor(0.0, requires_grad=True).to(pred)

    patch_size = pred.shape[0]
    h = pred.shape[2]
    w = pred.shape[3]
    x_index = torch.arange(0, w, 1).view(1, 1, w).repeat((1, h, 1)).to(pred) / w
    y_index = torch.arange(0, h, 1).view(1, h, 1).repeat((1, 1, w)).to(pred) / h
    smooth = 1e-8
    for i in range(patch_size):
        pred_centerx = (x_index * pred[i]).mean()
        pred_centery = (y_index * pred[i]).mean()

        target_centerx = (x_index * target[i]).mean()
        target_centery = (y_index * target[i]).mean()

        angle_loss = (4 / (torch.pi ** 2)) * (torch.square(torch.arctan((pred_centery) / (pred_centerx + smooth))
                                                           - torch.arctan(
            (target_centery) / (target_centerx + smooth))))

        pred_length = torch.sqrt(pred_centerx * pred_centerx + pred_centery * pred_centery + smooth)
        target_length = torch.sqrt(target_centerx * target_centerx + target_centery * target_centery + smooth)

        length_loss = (torch.min(pred_length, target_length)) / (torch.max(pred_length, target_length) + smooth)

        loss = loss + (1 - length_loss + angle_loss) / patch_size

    return loss

class SoftIoULoss(nn.Module):
    def __init__(self):
        super(SoftIoULoss, self).__init__()
    def forward(self, preds, gt_masks):
        if isinstance(preds, list) or isinstance(preds, tuple):
            # 若列表或者元组，每一个计算loss并且取平均
            loss_total = 0
            for i in range(len(preds)):
                # 新添加修改
                # pred = torch.nn.Sigmoid()(preds[i])
                # pred = torch.sigmoid(preds[i])

                pred = preds[i]
                smooth = 1
                intersection = pred * gt_masks
                loss = (intersection.sum() + smooth) / (pred.sum() + gt_masks.sum() -intersection.sum() + smooth)
                loss = 1 - loss.mean()
                loss_total = loss_total + loss
            return loss_total / len(preds)
        else:
            # 新添加修改
            # pred = torch.nn.Sigmoid()(preds)
            # pred = torch.sigmoid(preds)
            pred = preds  # 其它方法的head 输出时已经进行过sigmoid
            smooth = 1
            # print(pred.shape)
            # print(gt_masks.shape)
            intersection = pred * gt_masks
            loss = (intersection.sum() + smooth) / (pred.sum() + gt_masks.sum() -intersection.sum() + smooth)
            loss = 1 - loss.mean()
            return loss
def dice_loss(y_true, y_pred, smooth=1.0):
    intersection = torch.sum(y_true * y_pred)
    dice = (2.0 * intersection + smooth) / (torch.sum(y_true) + torch.sum(y_pred) + smooth)
    loss = 1.0 - dice
    return loss.mean()

class RecallLoss(nn.Module):
    """ An unofficial implementation of
        <Recall Loss for Imbalanced Image Classification and Semantic Segmentation>
        Created by: Zhang Shuai
        Email: shuaizzz666@gmail.com
        recall = TP / (TP + FN)
    Args:
        weight: An array of shape [C,]
        predict: A float32 tensor of shape [N, C, *], for Semantic segmentation task is [N, C, H, W]
        target: A int64 tensor of shape [N, *], for Semantic segmentation task is [N, H, W]
    Return:
        diceloss
    """
    def __init__(self, weight=None):
        super(RecallLoss, self).__init__()
        if weight is not None:
            weight = torch.Tensor(weight)
            self.weight = weight / torch.sum(weight) # Normalized weight
        self.smooth = 1e-5

    def forward(self, input, target):
        N, C = input.size()[:2]
        # _, predict = torch.max(input, 1)# # (N, C, *) ==> (N, 1, *)

        predict = input.view(N, 1, -1) # (N, 1, *)
        target = target.view(N, 1, -1) # (N, 1, *)
        last_size = target.size(-1)

        ## convert predict & target (N, 1, *) into one hot vector (N, C, *)
        # predict_onehot = torch.zeros((N, C, last_size)).cuda() # (N, 1, *) ==> (N, C, *)
        # predict_onehot.scatter_(1, predict, 1) # (N, C, *)
        # target_onehot = torch.zeros((N, C, last_size)).cuda() # (N, 1, *) ==> (N, C, *)
        # target_onehot.scatter_(1, target, 1) # (N, C, *)
        predict_onehot = predict>0.5
        target_onehot = target
        true_positive = torch.sum(predict_onehot * target_onehot, dim=2)  # (N, C)
        total_target = torch.sum(target_onehot, dim=2)  # (N, C)
        ## Recall = TP / (TP + FN)
        recall = (true_positive + self.smooth) / (total_target + self.smooth)  # (N, C)

        if hasattr(self, 'weight'):
            if self.weight.type() != input.type():
                self.weight = self.weight.type_as(input)
                recall = recall * self.weight * C  # (N, C)
        recall_loss = 1 - torch.mean(recall)  # 1

        return recall_loss
import torch
import torch.nn as nn
import torch.nn.functional as F
import mmcv
def get_class_weight(class_weight):
    """Get class weight for loss function.

    Args:
        class_weight (list[float] | str | None): If class_weight is a str,
            take it as a file name and read from it.
    """
    if isinstance(class_weight, str):
        # take it as a file path
        if class_weight.endswith('.npy'):
            class_weight = np.load(class_weight)
        else:
            # pkl, json or yaml
            class_weight = mmcv.load(class_weight)

    return class_weight


def reduce_loss(loss, reduction):
    """Reduce loss as specified.

    Args:
        loss (Tensor): Elementwise loss tensor.
        reduction (str): Options are "none", "mean" and "sum".

    Return:
        Tensor: Reduced loss tensor.
    """
    reduction_enum = F._Reduction.get_enum(reduction)
    # none: 0, elementwise_mean:1, sum: 2
    if reduction_enum == 0:
        return loss
    elif reduction_enum == 1:
        return loss.mean()
    elif reduction_enum == 2:
        return loss.sum()


def weight_reduce_loss(loss, weight=None, reduction='mean', avg_factor=None):
    """Apply element-wise weight and reduce loss.

    Args:
        loss (Tensor): Element-wise loss.
        weight (Tensor): Element-wise weights.
        reduction (str): Same as built-in losses of PyTorch.
        avg_factor (float): Average factor when computing the mean of losses.

    Returns:
        Tensor: Processed loss values.
    """
    # if weight is specified, apply element-wise weight
    if weight is not None:
        assert weight.dim() == loss.dim()
        if weight.dim() > 1:
            assert weight.size(1) == 1 or weight.size(1) == loss.size(1)
        loss = loss * weight

    # if avg_factor is not specified, just reduce the loss
    if avg_factor is None:
        loss = reduce_loss(loss, reduction)
    else:
        # if reduction is mean, then average the loss by avg_factor
        if reduction == 'mean':
            loss = loss.sum() / avg_factor
        # if reduction is 'none', then do nothing, otherwise raise an error
        elif reduction != 'none':
            raise ValueError('avg_factor can not be used with reduction="sum"')
    return loss


def lovasz_grad(gt_sorted):
    """Computes gradient of the Lovasz extension w.r.t sorted errors.

    See Alg. 1 in paper.
    """
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1. - intersection / union
    if p > 1:  # cover 1-pixel case
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def flatten_binary_logits(logits, labels, ignore_index=None):
    """Flattens predictions in the batch (binary case) Remove labels equal to
    'ignore_index'."""
    logits = logits.view(-1)
    labels = labels.view(-1)
    if ignore_index is None:
        return logits, labels
    valid = (labels != ignore_index)
    vlogits = logits[valid]
    vlabels = labels[valid]
    return vlogits, vlabels


def flatten_probs(probs, labels, ignore_index=None):
    """Flattens predictions in the batch."""
    if probs.dim() == 3:
        # assumes output of a sigmoid layer
        B, H, W = probs.size()
        probs = probs.view(B, 1, H, W)
    B, C, H, W = probs.size()
    probs = probs.permute(0, 2, 3, 1).contiguous().view(-1, C)  # B*H*W, C=P,C
    labels = labels.view(-1)
    if ignore_index is None:
        return probs, labels
    valid = (labels != ignore_index)
    vprobs = probs[valid.nonzero().squeeze()]
    vlabels = labels[valid]
    return vprobs, vlabels


def lovasz_hinge_flat(logits, labels):
    """Binary Lovasz hinge loss.

    Args:
        logits (torch.Tensor): [P], logits at each prediction
            (between -infty and +infty).
        labels (torch.Tensor): [P], binary ground truth labels (0 or 1).

    Returns:
        torch.Tensor: The calculated loss.
    """
    if len(labels) == 0:
        # only void pixels, the gradients should be 0
        return logits.sum() * 0.
    signs = 2. * labels.float() - 1.
    errors = (1. - logits * signs)
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    perm = perm.data
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    loss = torch.dot(F.relu(errors_sorted), grad)
    return loss


def lovasz_hinge(logits,
                 labels,
                 classes='present',
                 per_image=False,
                 class_weight=None,
                 reduction='mean',
                 avg_factor=None,
                 ignore_index=255):
    """Binary Lovasz hinge loss.

    Args:
        logits (torch.Tensor): [B, H, W], logits at each pixel
            (between -infty and +infty).
        labels (torch.Tensor): [B, H, W], binary ground truth masks (0 or 1).
        classes (str | list[int], optional): Placeholder, to be consistent with
            other loss. Default: None.
        per_image (bool, optional): If per_image is True, compute the loss per
            image instead of per batch. Default: False.
        class_weight (list[float], optional): Placeholder, to be consistent
            with other loss. Default: None.
        reduction (str, optional): The method used to reduce the loss. Options
            are "none", "mean" and "sum". This parameter only works when
            per_image is True. Default: 'mean'.
        avg_factor (int, optional): Average factor that is used to average
            the loss. This parameter only works when per_image is True.
            Default: None.
        ignore_index (int | None): The label index to be ignored. Default: 255.

    Returns:
        torch.Tensor: The calculated loss.
    """
    if per_image:
        loss = [
            lovasz_hinge_flat(*flatten_binary_logits(
                logit.unsqueeze(0), label.unsqueeze(0), ignore_index))
            for logit, label in zip(logits, labels)
        ]
        loss = weight_reduce_loss(
            torch.stack(loss), None, reduction, avg_factor)
    else:
        loss = lovasz_hinge_flat(
            *flatten_binary_logits(logits.squeeze(), labels.squeeze(), ignore_index))
    return loss


def lovasz_softmax_flat(probs, labels, classes='present', class_weight=None):
    """Multi-class Lovasz-Softmax loss.

    Args:
        probs (torch.Tensor): [P, C], class probabilities at each prediction
            (between 0 and 1).
        labels (torch.Tensor): [P], ground truth labels (between 0 and C - 1).
        classes (str | list[int], optional): Classes chosen to calculate loss.
            'all' for all classes, 'present' for classes present in labels, or
            a list of classes to average. Default: 'present'.
        class_weight (list[float], optional): The weight for each class.
            Default: None.

    Returns:
        torch.Tensor: The calculated loss.
    """
    if probs.numel() == 0:
        # only void pixels, the gradients should be 0
        return probs * 0.
    C = probs.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ['all', 'present'] else classes
    for c in class_to_sum:
        fg = (labels == c).float()  # foreground for class c
        if (classes == 'present' and fg.sum() == 0):
            continue
        if C == 1:
            if len(classes) > 1:
                raise ValueError('Sigmoid output possible only with 1 class')
            class_pred = probs[:, 0]
        else:
            class_pred = probs[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        perm = perm.data
        fg_sorted = fg[perm]
        loss = torch.dot(errors_sorted, lovasz_grad(fg_sorted))
        if class_weight is not None:
            loss *= class_weight[c]
        losses.append(loss)
    return torch.stack(losses).mean()


def lovasz_softmax(probs,
                   labels,
                   classes='present',
                   per_image=False,
                   class_weight=None,
                   reduction='mean',
                   avg_factor=None,
                   ignore_index=255):
    """Multi-class Lovasz-Softmax loss.

    Args:
        probs (torch.Tensor): [B, C, H, W], class probabilities at each
            prediction (between 0 and 1).
        labels (torch.Tensor): [B, H, W], ground truth labels (between 0 and
            C - 1).
        classes (str | list[int], optional): Classes chosen to calculate loss.
            'all' for all classes, 'present' for classes present in labels, or
            a list of classes to average. Default: 'present'.
        per_image (bool, optional): If per_image is True, compute the loss per
            image instead of per batch. Default: False.
        class_weight (list[float], optional): The weight for each class.
            Default: None.
        reduction (str, optional): The method used to reduce the loss. Options
            are "none", "mean" and "sum". This parameter only works when
            per_image is True. Default: 'mean'.
        avg_factor (int, optional): Average factor that is used to average
            the loss. This parameter only works when per_image is True.
            Default: None.
        ignore_index (int | None): The label index to be ignored. Default: 255.

    Returns:
        torch.Tensor: The calculated loss.
    """

    if per_image:
        loss = [
            lovasz_softmax_flat(
                *flatten_probs(
                    prob.unsqueeze(0), label.unsqueeze(0), ignore_index),
                classes=classes,
                class_weight=class_weight)
            for prob, label in zip(probs, labels)
        ]
        loss = weight_reduce_loss(
            torch.stack(loss), None, reduction, avg_factor)
    else:
        loss = lovasz_softmax_flat(
            *flatten_probs(probs, labels, ignore_index),
            classes=classes,
            class_weight=class_weight)
    return loss


class LovaszLoss(nn.Module):
    """LovaszLoss.

    This loss is proposed in `The Lovasz-Softmax loss: A tractable surrogate
    for the optimization of the intersection-over-union measure in neural
    networks <https://arxiv.org/abs/1705.08790>`_.

    Args:
        loss_type (str, optional): Binary or multi-class loss.
            Default: 'multi_class'. Options are "binary" and "multi_class".
        classes (str | list[int], optional): Classes chosen to calculate loss.
            'all' for all classes, 'present' for classes present in labels, or
            a list of classes to average. Default: 'present'.
        per_image (bool, optional): If per_image is True, compute the loss per
            image instead of per batch. Default: False.
        reduction (str, optional): The method used to reduce the loss. Options
            are "none", "mean" and "sum". This parameter only works when
            per_image is True. Default: 'mean'.
        class_weight (list[float] | str, optional): Weight of each class. If in
            str format, read them from a file. Defaults to None.
        loss_weight (float, optional): Weight of the loss. Defaults to 1.0.
        loss_name (str, optional): Name of the loss item. If you want this loss
            item to be included into the backward graph, `loss_` must be the
            prefix of the name. Defaults to 'loss_lovasz'.
    """

    def __init__(self,
                 loss_type='binary',
                 classes='present',
                 per_image=False,
                 reduction='none',
                 class_weight=None,
                 loss_weight=1.0,
                 loss_name='loss_lovasz'):
        super(LovaszLoss, self).__init__()
        assert loss_type in ('binary', 'multi_class'), "loss_type should be \
                                                    'binary' or 'multi_class'."

        if loss_type == 'binary':
            self.cls_criterion = lovasz_hinge
        else:
            self.cls_criterion = lovasz_softmax
        if not per_image:
            assert reduction == 'none', "reduction should be 'none' when \
                                                        per_image is False."

        self.classes = classes
        self.per_image = per_image
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.class_weight = get_class_weight(class_weight)
        self._loss_name = loss_name

    def forward(self,
                cls_score,
                label,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        """Forward function."""
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if self.class_weight is not None:
            class_weight = cls_score.new_tensor(self.class_weight)
        else:
            class_weight = None

        # if multi-class loss, transform logits to probs
        if self.cls_criterion == lovasz_softmax:
            cls_score = F.softmax(cls_score, dim=1)

        loss_cls = self.loss_weight * self.cls_criterion(
            cls_score,
            label,
            self.classes,
            self.per_image,
            class_weight=class_weight,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss_cls
class LKULoss(nn.Module):
    def __init__(self,):
        super(LKULoss, self).__init__()
        # self.size = patch_size
        # self.softiou = SoftIoULoss()
        # self.recall = RecallLoss()
        # self.bce = nn.BCELoss(reduction='mean')
        # self.psloss = pixelsumLoss()
        # self.bce_sum = nn.BCELoss(reduction='sum')
        self.lovaz = LovaszLoss()







    def forward(self, pred, gt_masks):
        # index, boxes = info
        b, _, _, _ = pred.shape
        # loss_img = self.softiou(pred, gt_masks)
        # loss_recall = self.recall(pred, gt_masks)
        #
        # loss_local = 0
        # for i in range(b):
        #     if i == 0:
        #         left = 0
        #     else:
        #         left = index[i-1]
        #     if left == index[i]:
        #         continue
        #     boxes_for_this_batch = boxes[i]
        #     loss_local_1 = 0
        #     for j in range(index[i]-left):
        #         x1,y1,x2,y2 = list(boxes_for_this_batch[j].squeeze().to(torch.int64))
        #         if int(y2-y1)==0 or int(x2-x1) == 0:
        #             continue
        #         loss_local_1 += dice_loss(twice[i,0,y1:y2,x1:x2].reshape(-1),gt_masks[i,0,y1:y2,x1:x2].reshape(-1))
        #     loss_local_1 = loss_local_1 / (index[i]-left)
        #     loss_local += loss_local_1
        # loss_local /= b

        # loss_twice = self.softiou(twice,gt_masks)



        loss_total = self.lovaz(pred,gt_masks)


        return loss_total

class ISNetLoss(nn.Module):   #为ISNet单独配置的损失
    def __init__(self):
        super(ISNetLoss, self).__init__()
        self.softiou = SoftIoULoss()
        self.bce = nn.BCELoss()
        self.grad = Get_gradient_nopadding()
        
    def forward(self, preds, gt_masks):
        edge_gt = self.grad(gt_masks.clone())
        
        ### img loss
        loss_img = self.softiou(preds[0], gt_masks)
        
        ### edge loss
        loss_edge = 10 * self.bce(preds[1], edge_gt)+ self.softiou(preds[1].sigmoid(), edge_gt)
        
        return loss_img + loss_edge



class IoULoss(nn.Module):
    def __init__(self):
        super(IoULoss, self).__init__()
    def forward(self, preds, gt_masks):
        if isinstance(preds, list) or isinstance(preds, tuple):
            # 若列表或者元组，每一个计算loss并且取平均
            loss_total = 0
            for i in range(len(preds)):
                pred = preds[i]
                new = torch.zeros_like(pred)
                mask = pred > 0
                new[mask] = pred[mask]
                pred = new
                smooth = 1
                intersection = pred * gt_masks
                loss = (intersection.sum()+smooth) / (pred.sum() + gt_masks.sum() -intersection.sum() + smooth)
                loss = 1 - loss.mean()
                loss_total = loss_total + loss
            return loss_total / len(preds)
        else:
            pred = preds
            # new = torch.zeros_like(pred)
            # mask = pred > 0.5
            # new[mask] = 1.0
            # pred = new
            smooth = 1
            intersection = pred * gt_masks
            loss = (intersection.sum() + smooth) / (pred.sum() + gt_masks.sum() -intersection.sum() + smooth)
            loss = 1 - loss.mean()
            return loss
# 新增修改
# class RepirLoss(nn.Module):
#     def __init__(self):
#         super(RepirLoss, self).__init__()
#         self.softiou = SoftIoULoss()
#         # self.softiou = FocalSoftIoULoss()
#         # self.softiou32 = SplitIoULoss(32)
#         self.iou = IoULoss()
#         #self.iou = FocalHardIoULoss1()
#
#         self.bce = nn.BCEWithLogitsLoss(reduction='mean',pos_weight=torch.tensor(10))
#         #self.psloss = pixelsumLoss()
#         self.bce_sum = nn.BCELoss(reduction='sum')
#         # 512*512 --> 2*2
#         self.pool2 = nn.MaxPool2d(kernel_size=256, stride=256)
#         # 512*512 --> 4*4
#         self.pool4 = nn.MaxPool2d(kernel_size=128, stride=128)
#         # 512*512 --> 8*8   256*256 --> 4*4
#         self.pool8 = nn.MaxPool2d(kernel_size=64, stride=64)
#         # 512*512 --> 16*16 256*256 --> 8*8
#         self.pool16 = nn.MaxPool2d(kernel_size=32, stride=32)
#         #                   256*256 --> 16*16
#         self.pool32 = nn.MaxPool2d(kernel_size=16, stride=16)
#         #                   256*256 --> 32*32
#         self.pool64 = nn.MaxPool2d(kernel_size=8, stride=8)
#         self.pool128 = nn.MaxPool2d(kernel_size=4, stride=4)
#         self.pool256 = nn.MaxPool2d(kernel_size=2, stride=2)
#
#         self.layer_lvl_num = 2
#
#         self.threshold = 0.45
#
#         #self.weighting = Aligned_MTL()
#         self.grad = Get_gradient_nopadding()
#         #self.vfocal = VFLoss()
#
#         self.up2x = nn.Upsample(scale_factor=2,mode='bilinear', align_corners=True)
#         self.up4x = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
#         self.up8x = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
#         self.up16x = nn.Upsample(scale_factor=16, mode='bilinear', align_corners=True)
#
#         # self.point_loss = HungarianMatcher(num_points=200)
#         # self.lovaze = LovaszSoftmax()
#         self.focal = nn.BCELoss()
#
#     def forward(self, pred, gt_masks):
#         pred_, classify_result= pred
#         b,_,_,_ = pred_.shape
#
#         with torch.no_grad():
#             if gt_masks.shape[-1] == 512:
#                 classify_gt = self.pool16(gt_masks)
#             else:
#                 classify_gt = self.pool32(gt_masks)
#
#
#         # for 1k
#         # loss_iou = self.iou(pred_, gt_masks)
#         # loss_class = self.iou(classify_result, classify_gt)
#         # loss_total = loss_iou+loss_class
#         # for NUDT
#         loss_total = self.softiou(pred_, gt_masks)
#
#         return loss_total
class RepirLoss(nn.Module):
    def __init__(self):
        super(RepirLoss, self).__init__()
        self.softiou = SoftIoULoss()
        # self.softiou = FocalSoftIoULoss()
        # self.softiou32 = SplitIoULoss(32)

        self.iou = IoULoss()
        #self.iou = FocalHardIoULoss1()

        self.l1 = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss(reduction='mean',pos_weight=torch.tensor(10))
        #self.psloss = pixelsumLoss()
        self.bce_sum = nn.BCELoss(reduction='sum')
        # 512*512 --> 2*2
        self.pool2 = nn.MaxPool2d(kernel_size=256, stride=256)
        # 512*512 --> 4*4
        self.pool4 = nn.MaxPool2d(kernel_size=128, stride=128)
        # 512*512 --> 8*8   256*256 --> 4*4
        self.pool8 = nn.MaxPool2d(kernel_size=64, stride=64)
        # 512*512 --> 16*16 256*256 --> 8*8
        self.pool16 = nn.MaxPool2d(kernel_size=32, stride=32)
        self.down16 = nn.Upsample(scale_factor=1/32,mode='bilinear')
        #                   256*256 --> 16*16
        self.pool32 = nn.MaxPool2d(kernel_size=16, stride=16)
        #                   256*256 --> 32*32
        self.pool64 = nn.MaxPool2d(kernel_size=8, stride=8)
        self.pool128 = nn.MaxPool2d(kernel_size=4, stride=4)
        self.pool256 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.layer_lvl_num = 2

        self.threshold = 0.45

        #self.weighting = Aligned_MTL()
        self.grad = Get_gradient_nopadding()
        #self.vfocal = VFLoss()


        self.up2x = nn.Upsample(scale_factor=2,mode='bilinear', align_corners=True)
        self.up4x = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.up8x = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.up16x = nn.Upsample(scale_factor=16, mode='bilinear', align_corners=True)

        # self.point_loss = HungarianMatcher(num_points=200)
        # self.lovaze = LovaszSoftmax()
        self.focal = nn.BCELoss()


    def forward(self, pred, gt_masks):
        pred_, classify_result= pred
        b,_,_,_ = pred_.shape

        with torch.no_grad():
            classify_gt = self.pool256(gt_masks)
        loss_class = self.iou(classify_result,classify_gt)
        # loss_class = self.softiou(classify_result,gt_masks)
        # loss_mse = self.amse(pred_, gt_masks)
        # loss_point = self.point_loss(pred_, gt_masks)
        # loss_dice = dice_loss(pred_, gt_masks.flatten(1),1)


        loss_iou = self.iou(pred_, gt_masks)

        # loss_total = idx_epoch/400 * loss_iou + (400 - idx_epoch)/400 * loss_class
        loss_total =  loss_iou + 0.8 * loss_class


        return loss_total


def FocalIoULoss(inputs, targets):
    "Non weighted version of Focal Loss"

    # def __init__(self, alpha=.25, gamma=2):
    #     super(WeightedFocalLoss, self).__init__()
    # targets =
    # inputs = torch.relu(inputs)
    [b, c, h, w] = inputs.size()

    # inputs = torch.nn.Sigmoid()(inputs)
    inputs = 0.999 * (inputs - 0.5) + 0.5
    BCE_loss = nn.BCELoss(reduction='none')(inputs, targets)
    intersection = torch.mul(inputs, targets)
    smooth = 1

    IoU = (intersection.sum() + smooth) / (inputs.sum() + targets.sum() - intersection.sum() + smooth)

    alpha = 0.75
    gamma = 2
    num_classes = 2
    # alpha_f = torch.tensor([alpha, 1 - alpha]).cuda()
    # alpha_f = torch.tensor([alpha, 1 - alpha])
    gamma = gamma
    size_average = True

    pt = torch.exp(-BCE_loss)

    F_loss = torch.mul(((1 - pt) ** gamma), BCE_loss)

    at = targets * alpha + (1 - targets) * (1 - alpha)

    F_loss = (1 - IoU) * (F_loss) ** (IoU * 0.5 + 0.5)

    F_loss_map = at * F_loss

    F_loss_sum = F_loss_map.sum()

    return F_loss_map, F_loss_sum

class FIoULoss(nn.Module):
    def __init__(self):
        super(FIoULoss, self).__init__()
    def forward(self, preds, gt_masks):
        if isinstance(preds, list) or isinstance(preds, tuple):
            # 若列表或者元组，每一个计算loss并且取平均
            loss_total = 0
            for i in range(len(preds)):
                # 新添加修改
                # pred = torch.nn.Sigmoid()(preds[i])
                # pred = torch.sigmoid(preds[i])

                pred = preds[i]
                _,loss = FocalIoULoss(pred,gt_masks)
                # loss = 1 - loss.mean()
                loss_total = loss_total + loss
            return loss_total / len(preds)
        else:
            # 新添加修改
            # pred = torch.nn.Sigmoid()(preds)
            # pred = torch.sigmoid(preds)
            pred = preds  # 其它方法的head 输出时已经进行过sigmoid
            smooth = 1
            # print(pred.shape)
            # print(gt_masks.shape)
            _,loss = FocalIoULoss(pred,gt_masks)
            # loss = 1 - loss.mean()
            return loss