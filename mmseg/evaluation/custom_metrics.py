from mmengine.evaluator import BaseMetric
import numpy as np
import torch
from mmengine.registry import METRICS
from mmseg.core.evaluation.metrics import eval_metrics

@METRICS.register_module()
class SegmentationMetrics(BaseMetric):
    """自定义分割评估指标：兼容 (pred, gt) 元组输入，并调用 mmseg 的 eval_metrics"""

    def __init__(self,
                 ignore_index=255,
                 metrics=['mIoU'],
                 nan_to_num=None,
                 collect_device='cpu',
                 prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ignore_index = ignore_index
        self.metrics = metrics
        self.nan_to_num = nan_to_num
        self.results = []

    def process(self, data_batch, data_samples):
        """将每个样本的预测与GT收集为 (pred, gt) 二元组"""
        for ds in data_samples:
            pred = getattr(getattr(ds, 'pred_sem_seg', None), 'data', None)
            gt = getattr(getattr(ds, 'gt_sem_seg', None), 'data', None)
            if isinstance(pred, torch.Tensor):
                pred = pred.squeeze().cpu().numpy()
            if isinstance(gt, torch.Tensor):
                gt = gt.squeeze().cpu().numpy()
            if pred is None or gt is None:
                continue
            self.results.append((pred, gt))

    def compute_metrics(self, results):
        """从收集到的 (pred, gt) 结果计算指标"""
        if not results:
            return {}

        # results 为 [(pred, gt), ...]
        pred_labels, gt_labels = zip(*results)

        # 估计类别数（基于GT）
        num_classes = int(max([np.max(gt) for gt in gt_labels if gt.size > 0])) + 1

        # 仅传支持的指标给 eval_metrics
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

        out = {}
        out['aAcc'] = float(all_acc)
        out['mAcc'] = float(np.nanmean(acc))
        if 'mIoU' in req:
            out['mIoU'] = float(np.nanmean(iou))
        if 'mDice' in req:
            out['mDice'] = float(np.nanmean(iou))
        if 'mFscore' in req:
            out['mFscore'] = float(np.nanmean(iou))
        return out