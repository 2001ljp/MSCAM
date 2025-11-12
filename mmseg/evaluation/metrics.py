# 创建文件: mmseg/evaluation/metrics.py
import torch
import numpy as np
from mmengine.evaluator import BaseMetric
from mmseg.registry import METRICS
from mmseg.core.evaluation.metrics import eval_metrics
from mmengine.registry import METRICS as MMENGINE_METRICS

@METRICS.register_module()
@MMENGINE_METRICS.register_module()
class IoUMetric(BaseMetric):
    """IoU评估指标，兼容mmengine和mmsegmentation
    
    Args:
        ignore_index (int): 评估时忽略的类别索引。默认为255。
        iou_metrics (list[str]): 要计算的IoU指标，可选['mIoU', 'mDice', 'mFscore']。
        nan_to_num (int, optional): 如果指定，NaN值将被替换为用户定义的数字。默认为None。
        beta (int): 决定在组合分数中召回率的权重。默认为1。
        collect_device (str): 用于在分布式训练期间从不同rank收集结果的设备名称。
        output_dir (str, optional): 输出预测的目录。默认为None。
        format_only (bool): 是否只格式化结果而不执行评估。默认为False。
        prefix (str, optional): 将添加到指标名称中的前缀，以区分不同评估器的同名指标。默认为None。
    """

    def __init__(self,
                 ignore_index=255,
                 iou_metrics=['mIoU'],
                 nan_to_num=None,
                 beta=1,
                 collect_device='cpu',
                 output_dir=None,
                 format_only=False,
                 prefix=None,
                 **kwargs):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ignore_index = ignore_index
        self.metrics = iou_metrics
        self.nan_to_num = nan_to_num
        self.beta = beta
        self.output_dir = output_dir
        self.format_only = format_only

    def process(self, data_batch, data_samples):
        """处理一批数据和数据样本。
        
        Args:
            data_batch (dict): 来自数据加载器的一批数据。
            data_samples (Sequence[dict]): 来自模型的一批输出。
        """
        # 从 data_batch 尝试拿 batch 级 GT，作为兜底
        batch_gts = []
        try:
            if isinstance(data_batch, dict):
                ds = data_batch.get('data_samples', None)
                if isinstance(ds, (list, tuple)) and len(ds) > 0:
                    for dsi in ds:
                        gt_tensor = None
                        if hasattr(dsi, 'gt_sem_seg') and hasattr(dsi.gt_sem_seg, 'data'):
                            gt_tensor = dsi.gt_sem_seg.data
                        batch_gts.append(gt_tensor)
                elif 'gt_semantic_seg' in data_batch and isinstance(data_batch['gt_semantic_seg'], torch.Tensor):
                    gtt = data_batch['gt_semantic_seg']  # [B,1,H,W] 或 [B,H,W]
                    if gtt.dim() == 3:
                        gtt = gtt.unsqueeze(1)
                    for i in range(gtt.size(0)):
                        batch_gts.append(gtt[i])
        except Exception:
            batch_gts = []

        # 提取预测和真实标签
        for idx, data_sample in enumerate(data_samples):
            pred_label = data_sample.pred_sem_seg.data.squeeze().cpu().numpy()
            # 获取真实标签：优先从 data_sample，缺失则用 batch_gts 对齐填充
            if hasattr(data_sample, 'gt_sem_seg') and hasattr(data_sample.gt_sem_seg, 'data'):
                gt_tensor = data_sample.gt_sem_seg.data
            elif idx < len(batch_gts) and isinstance(batch_gts[idx], torch.Tensor):
                gt_tensor = batch_gts[idx]
            else:
                # 如果实在拿不到 GT，则跳过该样本
                continue
            gt_label = gt_tensor.squeeze().cpu().numpy()

            # 存储结果
            self.results.append((pred_label, gt_label))

    def compute_metrics(self, results):
        """从处理后的结果计算指标。
        
        Args:
            results (list): 每个批次的处理结果。
            
        Returns:
            Dict[str, float]: 计算出的指标。键是指标的名称，值是相应的结果。
        """
        # 分离预测和真实标签
        pred_labels, gt_labels = zip(*results)
        
        # 获取类别数量
        num_classes = max([np.max(gt) for gt in gt_labels if len(gt) > 0]) + 1
        
        # 使用mmseg核心评估函数计算指标
        supported = {'mIoU', 'mDice', 'mFscore'}
        req = [m for m in (self.metrics or []) if m in supported]
        if not req:
            req = ['mIoU']

        all_acc, acc, iou = eval_metrics(
            results=pred_labels,
            gt_seg_maps=gt_labels,
            num_classes=num_classes,
            ignore_index=self.ignore_index,
            metrics=req,
            nan_to_num=self.nan_to_num
        )
        
        # 构建返回的指标字典
        eval_results = {}
        
        # 总体准确率
        eval_results['aAcc'] = float(all_acc)
        
        # 类别准确率
        eval_results['mAcc'] = float(np.nanmean(acc))
        
        # 根据请求的指标添加结果
        if 'mIoU' in req:
            eval_results['mIoU'] = float(np.nanmean(iou))
        if 'mDice' in req:
            eval_results['mDice'] = float(np.nanmean(iou))
        if 'mFscore' in req:
            eval_results['mFscore'] = float(np.nanmean(iou))
        # 返回计算的指标
        return eval_results