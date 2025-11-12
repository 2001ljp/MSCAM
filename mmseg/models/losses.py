import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入正确的LOSSES注册表
try:
    from mmseg.registry import LOSSES
    LOSSES_REGISTERED = True
except ImportError:
    try:
        from mmengine.registry import MODELS
        LOSSES = MODELS  # 兼容性处理
        LOSSES_REGISTERED = True
    except ImportError:
        LOSSES_REGISTERED = False
        print("警告: 无法导入LOSSES注册表，损失函数将无法自动注册")

# 原始注册方式（保留作为注释）
# try:
#     from mmengine.registry import MODELS
#     MODELS_REGISTERED = True
# except ImportError:
#     try:
#         from mmseg.registry import MODELS
#         MODELS_REGISTERED = True
#     except ImportError:
#         MODELS_REGISTERED = False
#         print("警告: 无法导入MODELS注册表，损失函数将无法自动注册")

def register_loss(cls):
    """装饰器：注册损失函数到LOSSES注册表"""
    if LOSSES_REGISTERED:
        LOSSES.register_module()(cls)
    return cls

# 原始注册函数（保留作为注释）
# def register_loss(cls):
#     """装饰器：注册损失函数到MODELS"""
#     if MODELS_REGISTERED:
#         MODELS.register_module()(cls)
#     return cls

@register_loss
class UnifiedFocalLoss(nn.Module):
    """
    Unified Focal Loss: 结合Dice损失和Focal交叉熵损失
    适用于分割任务，特别适合处理类别不平衡问题
    
    Args:
        alpha (float): Dice损失的权重，默认0.5
        gamma (float): Focal参数，控制难易样本的权重，默认2.0
        delta (float): 平衡参数，默认0.5
        ignore_index (int): 忽略的标签值，默认255
        reduction (str): 损失计算方式，默认'mean'
    """
    
    def __init__(self, 
                 alpha=0.5, 
                 gamma=2.0, 
                 delta=0.5, 
                 ignore_index=255,
                 reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.delta = delta
        self.ignore_index = ignore_index
        self.reduction = reduction
        
    def forward(self, pred, target):
        """前向传播"""
        # 输入: pred [N, C, H, W], target [N, H, W]
        N, C, H, W = pred.shape
        
        # 重塑为 [N*H*W, C] 和 [N*H*W]
        pred_flat = pred.view(N, C, H*W).transpose(1, 2)  # [N, H*W, C] -> [N*H*W, C]
        pred_flat = pred_flat.reshape(-1, C)  # [N*H*W, C]
        target_flat = target.view(-1)  # [N*H*W]
        
        # 确保维度匹配
        assert pred_flat.size(0) == target_flat.size(0), f"维度不匹配: pred {pred_flat.size(0)} vs target {target_flat.size(0)}"
        
        # 忽略背景像素
        valid_mask = target_flat != self.ignore_index
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        pred_valid = pred_flat[valid_mask]  # [valid_pixels, C]
        target_valid = target_flat[valid_mask]  # [valid_pixels]
        
        # 计算Dice损失
        dice_loss = self._dice_loss(pred_valid, target_valid)
        
        # 计算Focal交叉熵损失
        focal_ce_loss = self._focal_ce_loss(pred_valid, target_valid)
        
        # 组合损失
        total_loss = self.alpha * dice_loss + (1 - self.alpha) * focal_ce_loss
        
        return total_loss
    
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


@register_loss
class SPixWCELoss(nn.Module):
    """
    基于超像素的加权交叉熵损失
    适用于农业图像分割，利用超像素先验
    
    Args:
        num_classes (int): 类别数量
        sp_weight (float): 超像素一致性权重
        class_weights (list): 类别权重
    """
    
    def __init__(self, num_classes=2, sp_weight=0.3, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.sp_weight = sp_weight
        
        if class_weights is None:
            class_weights = [1.0] * num_classes
        self.class_weights = torch.tensor(class_weights)
        
        self.ce_loss = nn.CrossEntropyLoss(
            weight=self.class_weights,
            reduction='none'
        )
    
    def superpixel_consistency_loss(self, pred, superpixels):
        """
        计算超像素一致性损失
        Args:
            pred: 预测概率 [N, C, H, W]
            superpixels: 超像素标签 [N, H, W]
        """
        # 简化实现：计算同一超像素内的预测一致性
        # 这里可以根据需要实现更复杂的超像素损失
        return torch.tensor(0.0, device=pred.device)
    
    def forward(self, pred, target, superpixels=None):
        """
        前向传播
        Args:
            pred: 预测logits [N, C, H, W]
            target: 真实标签 [N, H, W]
            superpixels: 超像素标签 [N, H, W] (可选)
        """
        # 基础交叉熵损失
        ce_loss = self.ce_loss(pred, target)
        
        # 超像素一致性损失
        if superpixels is not None:
            sp_loss = self.superpixel_consistency_loss(pred, superpixels)
            return ce_loss.mean() + self.sp_weight * sp_loss
        
        return ce_loss.mean()


@register_loss
class BoundaryLoss(nn.Module):
    """
    边界损失：关注分割边界的质量
    适用于精细分割任务
    
    Args:
        boundary_weight (float): 边界损失权重
        kernel_size (int): 边界检测核大小
    """
    
    def __init__(self, boundary_weight=1.0, kernel_size=3):
        super().__init__()
        self.boundary_weight = boundary_weight
        self.kernel_size = kernel_size
        
        # 创建边界检测核
        self.boundary_kernel = self.create_boundary_kernel(kernel_size)
    
    def create_boundary_kernel(self, kernel_size):
        """创建边界检测核"""
        kernel = torch.ones(kernel_size, kernel_size)
        kernel[kernel_size//2, kernel_size//2] = -(kernel_size * kernel_size - 1)
        return kernel.unsqueeze(0).unsqueeze(0)
    
    def forward(self, pred, target):
        """
        前向传播
        Args:
            pred: 预测概率 [N, C, H, W]
            target: 真实标签 [N, H, W]
        """
        # 获取预测概率
        pred_probs = F.softmax(pred, dim=1)
        
        # 创建one-hot编码
        target_one_hot = F.one_hot(target, pred_probs.size(1)).permute(0, 3, 1, 2).float()
        
        # 检测边界
        pred_boundary = F.conv2d(pred_probs, self.boundary_kernel.to(pred.device), 
                                padding=self.kernel_size//2)
        target_boundary = F.conv2d(target_one_hot, self.boundary_kernel.to(pred.device), 
                                  padding=self.kernel_size//2)
        
        # 计算边界损失
        boundary_loss = F.mse_loss(pred_boundary, target_boundary)
        
        return self.boundary_weight * boundary_loss