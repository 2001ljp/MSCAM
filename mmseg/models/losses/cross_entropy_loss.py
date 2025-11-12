import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import LOSSES
from .utils import weight_reduce_loss


def cross_entropy(pred,
                  label,
                  weight=None,
                  class_weight=None,
                  reduction='mean',
                  avg_factor=None,
                  ignore_index=-100):
    """The wrapper function for :func:`F.cross_entropy`"""
    # class_weight is a manual rescaling weight given to each class.
    # If given, has to be a Tensor of size C element-wise losses
    loss = F.cross_entropy(
        pred,
        label,
        weight=class_weight,
        reduction='none',
        ignore_index=ignore_index)

    # apply weights and do the reduction
    if weight is not None:
        weight = weight.float()
    loss = weight_reduce_loss(
        loss, weight=weight, reduction=reduction, avg_factor=avg_factor)

    return loss


def _expand_onehot_labels(labels, label_weights, target_shape, ignore_index):
    """Expand onehot labels to match the size of prediction."""
    bin_labels = labels.new_zeros(target_shape)
    valid_mask = (labels >= 0) & (labels != ignore_index)
    inds = torch.nonzero(valid_mask, as_tuple=True)

    if inds[0].numel() > 0:
        if labels.dim() == 3:
            bin_labels[inds[0], labels[valid_mask], inds[1], inds[2]] = 1
        else:
            bin_labels[inds[0], labels[valid_mask]] = 1

    valid_mask = valid_mask.unsqueeze(1).expand(target_shape).float()
    if label_weights is None:
        bin_label_weights = valid_mask
    else:
        bin_label_weights = label_weights.unsqueeze(1).expand(target_shape)
        bin_label_weights *= valid_mask

    return bin_labels, bin_label_weights


def binary_cross_entropy(pred,
                         label,
                         weight=None,
                         reduction='mean',
                         avg_factor=None,
                         class_weight=None,
                         ignore_index=255):
    """Calculate the binary CrossEntropy loss.

    Args:
        pred (torch.Tensor): The prediction with shape (N, 1).
        label (torch.Tensor): The learning label of the prediction.
        weight (torch.Tensor, optional): Sample-wise loss weight.
        reduction (str, optional): The method used to reduce the loss.
            Options are "none", "mean" and "sum".
        avg_factor (int, optional): Average factor that is used to average
            the loss. Defaults to None.
        class_weight (list[float], optional): The weight for each class.
        ignore_index (int | None): The label index to be ignored. Default: 255

    Returns:
        torch.Tensor: The calculated loss
    """
    if pred.dim() != label.dim():
        assert (pred.dim() == 2 and label.dim() == 1) or (
                pred.dim() == 4 and label.dim() == 3), \
            'Only pred shape [N, C], label shape [N] or pred shape [N, C, ' \
            'H, W], label shape [N, H, W] are supported'
        label, weight = _expand_onehot_labels(label, weight, pred.shape,
                                              ignore_index)

    # weighted element-wise losses
    if weight is not None:
        weight = weight.float()
    loss = F.binary_cross_entropy_with_logits(
        pred, label.float(), pos_weight=class_weight, reduction='none')
    # do the reduction for the weighted loss
    loss = weight_reduce_loss(
        loss, weight, reduction=reduction, avg_factor=avg_factor)

    return loss


def mask_cross_entropy(pred,
                       target,
                       label,
                       reduction='mean',
                       avg_factor=None,
                       class_weight=None,
                       ignore_index=None):
    """Calculate the CrossEntropy loss for masks.

    Args:
        pred (torch.Tensor): The prediction with shape (N, C), C is the number
            of classes.
        target (torch.Tensor): The learning label of the prediction.
        label (torch.Tensor): ``label`` indicates the class label of the mask'
            corresponding object. This will be used to select the mask in the
            of the class which the object belongs to when the mask prediction
            if not class-agnostic.
        reduction (str, optional): The method used to reduce the loss.
            Options are "none", "mean" and "sum".
        avg_factor (int, optional): Average factor that is used to average
            the loss. Defaults to None.
        class_weight (list[float], optional): The weight for each class.
        ignore_index (None): Placeholder, to be consistent with other loss.
            Default: None.

    Returns:
        torch.Tensor: The calculated loss
    """
    assert ignore_index is None, 'BCE loss does not support ignore_index'
    # TODO: handle these two reserved arguments
    assert reduction == 'mean' and avg_factor is None
    num_rois = pred.size()[0]
    inds = torch.arange(0, num_rois, dtype=torch.long, device=pred.device)
    pred_slice = pred[inds, label].squeeze(1)
    return F.binary_cross_entropy_with_logits(
        pred_slice, target, weight=class_weight, reduction='mean')[None]


@LOSSES.register_module()
class CrossEntropyLoss(nn.Module):
    """CrossEntropyLoss.

    Args:
        use_sigmoid (bool, optional): Whether the prediction uses sigmoid
            of softmax. Defaults to False.
        use_mask (bool, optional): Whether to use mask cross entropy loss.
            Defaults to False.
        reduction (str, optional): . Defaults to 'mean'.
            Options are "none", "mean" and "sum".
        class_weight (list[float], optional): Weight of each class.
            Defaults to None.
        loss_weight (float, optional): Weight of the loss. Defaults to 1.0.
    """

    def __init__(self,
                 use_sigmoid=False,
                 use_mask=False,
                 reduction='mean',
                 class_weight=None,
                 loss_weight=1.0):
        super(CrossEntropyLoss, self).__init__()
        assert (use_sigmoid is False) or (use_mask is False)
        self.use_sigmoid = use_sigmoid
        self.use_mask = use_mask
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.class_weight = class_weight

        if self.use_sigmoid:
            self.cls_criterion = binary_cross_entropy
        elif self.use_mask:
            self.cls_criterion = mask_cross_entropy
        else:
            self.cls_criterion = cross_entropy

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
        loss_cls = self.loss_weight * self.cls_criterion(
            cls_score,
            label,
            weight,
            class_weight=class_weight,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss_cls


# 新增：Unified Focal Loss（保留原有代码作为注释）
@LOSSES.register_module()
class UnifiedFocalLoss(nn.Module):
    """
    Unified Focal Loss: 结合Dice损失和Focal交叉熵损失
    适用于分割任务，特别适合处理类别不平衡问题
    
    这个损失函数专门为水稻病害分割任务设计，能够：
    1. 处理类别不平衡问题（通过Focal Loss）
    2. 提高分割边界质量（通过Dice Loss）
    3. 适合小目标检测（病斑区域通常较小）
    
    Args:
        alpha (float): Dice损失的权重，默认0.5
        gamma (float): Focal参数，控制难易样本的权重，默认2.0
        delta (float): 平衡参数，默认0.5（暂未使用，保留用于未来扩展）
        ignore_index (int): 忽略的标签值，默认255
        loss_weight (float): 损失权重，默认1.0
    """
    
    def __init__(self, 
                 alpha=0.5, 
                 gamma=2.0, 
                 delta=0.5, 
                 ignore_index=255,
                 loss_weight=1.0):
        super(UnifiedFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.delta = delta
        self.ignore_index = ignore_index
        self.loss_weight = loss_weight
        
    def forward(self, cls_score, label, weight=None, **kwargs):
        """前向传播"""
        # 输入: cls_score [N, C, H, W], label [N, H, W]
        N, C, H, W = cls_score.shape
        
        # 重塑为 [N*H*W, C] 和 [N*H*W]
        pred_flat = cls_score.view(N, C, H*W).transpose(1, 2)  # [N, H*W, C]
        pred_flat = pred_flat.contiguous().view(-1, C)  # [N*H*W, C]
        target_flat = label.view(-1)  # [N*H*W]
        
        # 确保维度匹配
        assert pred_flat.size(0) == target_flat.size(0), f"维度不匹配: pred {pred_flat.size(0)} vs target {target_flat.size(0)}"
        
        # 忽略背景像素
        valid_mask = target_flat != self.ignore_index
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=cls_score.device, requires_grad=True)
        
        pred_valid = pred_flat[valid_mask]  # [valid_pixels, C]
        target_valid = target_flat[valid_mask]  # [valid_pixels]
        
        # 计算Dice损失
        dice_loss = self._dice_loss(pred_valid, target_valid)
        
        # 计算Focal交叉熵损失
        focal_ce_loss = self._focal_ce_loss(pred_valid, target_valid)
        
        # 组合损失
        total_loss = self.alpha * dice_loss + (1 - self.alpha) * focal_ce_loss
        
        return self.loss_weight * total_loss
    
    def _dice_loss(self, pred, target):
        """计算Dice损失"""
        # 输入: pred [valid_pixels, C], target [valid_pixels]
        pred_probs = F.softmax(pred, dim=1)
        num_classes = pred_probs.size(1)
        target_one_hot = F.one_hot(target, num_classes).float()
        
        # 计算Dice损失
        intersection = (pred_probs * target_one_hot).sum(dim=0)
        union = pred_probs.sum(dim=0) + target_one_hot.sum(dim=0)
        
        # 避免除零
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        dice_loss = 1.0 - dice.mean()
        
        return dice_loss
    
    def _focal_ce_loss(self, pred, target):
        """计算Focal交叉熵损失"""
        # 输入: pred [valid_pixels, C], target [valid_pixels]
        # 计算交叉熵
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        
        # 获取预测概率
        pred_probs = F.softmax(pred, dim=1)
        target_probs = F.one_hot(target, pred_probs.size(1)).float()
        
        # 计算概率
        pt = (pred_probs * target_probs).sum(dim=1)
        
        # Focal权重
        focal_weight = (1 - pt) ** self.gamma
        
        # 应用focal权重
        focal_loss = focal_weight * ce_loss
        
        return focal_loss.mean()


# 新增：基于超像素的加权交叉熵损失（保留原有代码作为注释）
@LOSSES.register_module()
class SPixWCELoss(nn.Module):
    """
    基于超像素的加权交叉熵损失
    适用于农业图像分割，利用超像素先验
    
    Args:
        num_classes (int): 类别数量
        sp_weight (float): 超像素一致性权重
        class_weights (list): 类别权重
        ignore_index (int): 忽略的标签值，默认255
        loss_weight (float): 损失权重，默认1.0
    """
    
    def __init__(self, num_classes=2, sp_weight=0.3, class_weights=None, 
                 ignore_index=255, loss_weight=1.0):
        super(SPixWCELoss, self).__init__()
        self.num_classes = num_classes
        self.sp_weight = sp_weight
        self.ignore_index = ignore_index
        self.loss_weight = loss_weight
        
        if class_weights is None:
            class_weights = [1.0] * num_classes
        self.class_weights = torch.tensor(class_weights)
        
    def forward(self, cls_score, label, weight=None, superpixels=None, **kwargs):
        """
        前向传播
        Args:
            cls_score: 预测logits [N, C, H, W]
            label: 真实标签 [N, H, W]
            superpixels: 超像素标签 [N, H, W] (可选)
        """
        # 基础加权交叉熵损失
        if self.class_weights.device != cls_score.device:
            self.class_weights = self.class_weights.to(cls_score.device)
        
        ce_loss = F.cross_entropy(
            cls_score, label, 
            weight=self.class_weights, 
            ignore_index=self.ignore_index, 
            reduction='mean'
        )
        
        # 超像素一致性损失（简化实现）
        if superpixels is not None:
            sp_loss = self._superpixel_consistency_loss(cls_score, superpixels)
            return self.loss_weight * (ce_loss + self.sp_weight * sp_loss)
        
        return self.loss_weight * ce_loss
    
    def _superpixel_consistency_loss(self, pred, superpixels):
        """
        计算超像素一致性损失
        Args:
            pred: 预测概率 [N, C, H, W]
            superpixels: 超像素标签 [N, H, W]
        """
        # 简化实现：计算同一超像素内的预测一致性
        # 这里可以根据需要实现更复杂的超像素损失
        return torch.tensor(0.0, device=pred.device)


# 新增：边界损失（保留原有代码作为注释）
@LOSSES.register_module()
class BoundaryLoss(nn.Module):
    """
    边界损失：关注分割边界的质量
    适用于精细分割任务，特别是病害边界检测
    
    Args:
        boundary_weight (float): 边界损失权重
        kernel_size (int): 边界检测核大小
        ignore_index (int): 忽略的标签值，默认255
        loss_weight (float): 损失权重，默认1.0
    """
    
    def __init__(self, boundary_weight=1.0, kernel_size=3, 
                 ignore_index=255, loss_weight=1.0):
        super(BoundaryLoss, self).__init__()
        self.boundary_weight = boundary_weight
        self.kernel_size = kernel_size
        self.ignore_index = ignore_index
        self.loss_weight = loss_weight
        
        # 创建边界检测核
        self.register_buffer('boundary_kernel', self._create_boundary_kernel(kernel_size))
    
    def _create_boundary_kernel(self, kernel_size):
        """创建边界检测核"""
        kernel = torch.ones(1, 1, kernel_size, kernel_size)
        kernel[0, 0, kernel_size//2, kernel_size//2] = -(kernel_size * kernel_size - 1)
        return kernel
    
    def forward(self, cls_score, label, weight=None, **kwargs):
        """
        前向传播
        Args:
            cls_score: 预测概率 [N, C, H, W]
            label: 真实标签 [N, H, W]
        """
        # 获取预测概率
        pred_probs = F.softmax(cls_score, dim=1)
        
        # 创建one-hot编码
        num_classes = pred_probs.size(1)
        target_one_hot = F.one_hot(label, num_classes).permute(0, 3, 1, 2).float()
        
        # 处理ignore_index
        if self.ignore_index is not None:
            valid_mask = (label != self.ignore_index).unsqueeze(1).float()
            target_one_hot = target_one_hot * valid_mask
            pred_probs = pred_probs * valid_mask
        
        # 检测边界
        boundary_kernel = self.boundary_kernel.to(cls_score.device)
        pred_boundary = F.conv2d(pred_probs, boundary_kernel, 
                                padding=self.kernel_size//2, groups=num_classes)
        target_boundary = F.conv2d(target_one_hot, boundary_kernel, 
                                  padding=self.kernel_size//2, groups=num_classes)
        
        # 计算边界损失
        boundary_loss = F.mse_loss(pred_boundary, target_boundary)
        
        return self.loss_weight * self.boundary_weight * boundary_loss
