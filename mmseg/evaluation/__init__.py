# 创建文件: mmseg/evaluation/__init__.py
from .metrics import IoUMetric
# 为向后兼容添加IoU别名
IoU = IoUMetric  # 假设IoUMetric是IoU的新名称

__all__ = ['IoUMetric']