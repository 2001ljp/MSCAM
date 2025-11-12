from .accuracy import Accuracy, accuracy
from .cross_entropy_loss import (CrossEntropyLoss, binary_cross_entropy,
                                 cross_entropy, mask_cross_entropy, 
                                 UnifiedFocalLoss, SPixWCELoss, BoundaryLoss)  # 新增损失函数
from .lovasz_loss import LovaszLoss
from .utils import reduce_loss, weight_reduce_loss, weighted_loss

# 原始导入（保留作为注释）
# from .accuracy import Accuracy, accuracy
# from .cross_entropy_loss import (CrossEntropyLoss, binary_cross_entropy,
#                                  cross_entropy, mask_cross_entropy)
# from .lovasz_loss import LovaszLoss
# from .utils import reduce_loss, weight_reduce_loss, weighted_loss

__all__ = [
    'accuracy', 'Accuracy', 'cross_entropy', 'binary_cross_entropy',
    'mask_cross_entropy', 'CrossEntropyLoss', 'reduce_loss',
    'weight_reduce_loss', 'weighted_loss', 'LovaszLoss',
    'UnifiedFocalLoss', 'SPixWCELoss', 'BoundaryLoss'  # 新增损失函数
]
