# mmseg/models/wrapper.py
import torch
from typing import Any, Dict, List, Tuple, Optional
from mmengine.structures import BaseDataElement

class ModelWrapper(torch.nn.Module):
    """
    包装老/新接口的分割模型，确保：
    - train_step 能从新/旧 batch 中取到输入与标签，并负责 update_params
    - val_step 返回 [(pred, gt), ...]，以匹配你自定义 metrics.py 的 compute_metrics(zip(*results))
    """

    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    # -----------------------
    # 工具函数：解包/规范化
    # -----------------------
    def _to_tensor(self, x):
        """把 DataContainer/list 统一解成 Tensor[B,C,H,W]"""
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x
        # 兼容 mmcv DataContainer
        if hasattr(x, 'data'):
            x = x.data
        # list[Tensor] -> stack
        if isinstance(x, (list, tuple)) and len(x) > 0:
            if all(isinstance(t, torch.Tensor) for t in x):
                try:
                    return torch.stack(list(x), dim=0)
                except Exception:
                    # 退路：逐个扩 batch 再 cat
                    x = [t.unsqueeze(0) if t.dim() == 3 else t for t in x]
                    return torch.cat(x, dim=0)
            # 遇到 list[list[Tensor]] 的奇葩情况，取第0列
            if isinstance(x[0], (list, tuple)) and len(x[0]) > 0 and isinstance(x[0][0], torch.Tensor):
                x = [t[0] for t in x]
                return torch.stack(x, dim=0)
        return None

    def _unwrap_metas(self, metas, batch_size: int, like_tensor: Optional[torch.Tensor] = None) -> List[Dict]:
        """把 meta 解成 list[dict]（长度=B）；必要时构造默认 meta"""
        if metas is None:
            if like_tensor is not None and isinstance(like_tensor, torch.Tensor) and like_tensor.dim() == 4:
                _, _, h, w = like_tensor.shape
                d = {'ori_shape': (h, w), 'img_shape': (h, w), 'pad_shape': (h, w),
                     'scale_factor': 1.0, 'flip': False, 'flip_direction': None}
                return [d.copy() for _ in range(batch_size)]
            return [dict() for _ in range(batch_size)]

        if hasattr(metas, 'data'):
            metas = metas.data

        out = []
        if isinstance(metas, (list, tuple)):
            for m in metas:
                if isinstance(m, dict):
                    out.append(m)
                elif isinstance(m, BaseDataElement):
                    d = dict(getattr(m, 'metainfo', {}) or {})
                    for k in ['ori_shape', 'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction']:
                        if hasattr(m, k):
                            d[k] = getattr(m, k)
                    if 'img_shape' in d and 'ori_shape' not in d:
                        d['ori_shape'] = d['img_shape']
                    out.append(d)
                else:
                    out.append(dict())
        else:
            out = [metas for _ in range(batch_size)]

        if len(out) == 1 and batch_size > 1:
            out = out * batch_size
        return out

    def _unwrap_gt(self, gt, batch_size: int) -> List[Optional[torch.Tensor]]:
        """把 GT 解成 list[Tensor(1,H,W)] 长度=B；不存在则返回 [None]*B"""
        if gt is None:
            return [None] * batch_size

        if hasattr(gt, 'data'):
            gt = gt.data

        res = []
        if isinstance(gt, torch.Tensor):
            # 可能是 [B,H,W] 或 [B,1,H,W]
            if gt.dim() == 3:
                for i in range(gt.size(0)):
                    res.append(gt[i].unsqueeze(0))
            elif gt.dim() == 4:
                for i in range(gt.size(0)):
                    res.append(gt[i])
            else:
                res = [None] * batch_size
        elif isinstance(gt, (list, tuple)):
            for g in gt:
                if hasattr(g, 'data'):
                    g = g.data
                if isinstance(g, torch.Tensor):
                    if g.dim() == 2:
                        g = g.unsqueeze(0)
                    res.append(g)
                else:
                    res.append(None)
            if len(res) == 1 and batch_size > 1:
                res = res * batch_size
        else:
            res = [None] * batch_size

        return res

    def _get_new_api(self, data_batch) -> Tuple[Optional[torch.Tensor], Any]:
        """尝试从新接口取 inputs + data_samples"""
        inputs = data_batch.get('inputs', None)
        data_samples = data_batch.get('data_samples', None) or data_batch.get('data_sample', None)
        if inputs is not None and not isinstance(inputs, torch.Tensor):
            inputs = self._to_tensor(inputs)
        if isinstance(inputs, torch.Tensor) and data_samples is not None:
            return inputs, data_samples
        return None, None

    def _get_old_api(self, data_batch) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        """尝试从老接口取 img (+ img_metas / gt_semantic_seg)"""
        img = data_batch.get('img', None) or data_batch.get('imgs', None)
        if img is not None and not isinstance(img, torch.Tensor):
            img = self._to_tensor(img)
        if not isinstance(img, torch.Tensor):
            return None, {}

        meta_like = data_batch.get('img_metas', None) or data_batch.get('img_meta', None)
        gt = data_batch.get('gt_semantic_seg', None)
        return img, {'img_metas': meta_like, 'gt': gt}

    # -----------------------
    # 训练
    # -----------------------
    def train_step(self, data_batch, optim_wrapper=None, **kwargs):
        """
        返回 dict，其中至少包含 'loss'；此处我们自己做参数更新（update_params）
        """
        # 1) 优先新接口
        inputs, data_samples = self._get_new_api(data_batch)
        if inputs is not None:
            # 新接口：直接得到 losses 字典
            losses = self.model(inputs, data_samples=data_samples, mode='loss')
        else:
            # 2) 老接口
            img, pack = self._get_old_api(data_batch)
            if img is None:
                print('train_step: no valid inputs')
                return {}
            B = img.size(0)
            img_metas = self._unwrap_metas(pack.get('img_metas', None), B, like_tensor=img)
            # gt 可能是 list[Tensor] 或 [B,1,H,W]
            gt_list = self._unwrap_gt(pack.get('gt', None), B)
            # 堆叠成 [B,1,H,W]（若都存在）
            gt_tensor = None
            if all(g is not None for g in gt_list):
                gt_tensor = torch.stack([g if g.dim() == 3 else g.unsqueeze(0) for g in gt_list], dim=0).squeeze(1)
                # squeeze(1) 后形状 [B,H,W]，绝大多数老接口 forward_train 可以接受；如需 [B,1,H,W] 可改回
                # gt_tensor = torch.stack([g for g in gt_list], dim=0)  # -> [B,1,H,W]

            # 调用老接口 forward_train 或前向
            if hasattr(self.model, 'forward_train'):
                if gt_tensor is not None:
                    losses = self.model.forward_train(img, img_metas, gt_semantic_seg=gt_tensor)
                else:
                    losses = self.model.forward_train(img, img_metas)
            else:
                losses = self.model(img=img, img_metas=img_metas, return_loss=True,
                                    gt_semantic_seg=gt_tensor)

        # 3) 归并 total_loss 并更新参数
        if isinstance(losses, dict):
            total_loss = 0.0
            for v in losses.values():
                if isinstance(v, torch.Tensor):
                    total_loss = total_loss + v
                elif isinstance(v, (list, tuple)):
                    for item in v:
                        if isinstance(item, torch.Tensor):
                            total_loss = total_loss + item
            if not isinstance(total_loss, torch.Tensor):
                total_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        elif isinstance(losses, torch.Tensor):
            total_loss = losses
            losses = {'loss': losses}
        else:
            total_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
            losses = {'loss': total_loss}

        if optim_wrapper is not None:
            optim_wrapper.update_params(total_loss)

        # 返回给 Runner 的最小字段
        with torch.no_grad():
            log_vars = {k: (v.item() if isinstance(v, torch.Tensor) else float(v))
                        for k, v in losses.items() if isinstance(v, (torch.Tensor, float, int))}
        num_samples = inputs.size(0) if isinstance(inputs, torch.Tensor) else \
                      (data_batch.get('img', None).size(0) if isinstance(data_batch.get('img', None), torch.Tensor) else 0)
        return dict(loss=total_loss, log_vars=log_vars, num_samples=num_samples)

    # -----------------------
    # 验证（关键：返回[(pred, gt), ...]）
    # -----------------------
    def val_step(self, data_batch, optimizer=None, **kwargs):
        # 1) 新接口：mode='predict' 得到 SegDataSample 列表
        inputs, data_samples = self._get_new_api(data_batch)
        if inputs is not None:
            preds = self.model(inputs, data_samples=data_samples, mode='predict')  # list[SegDataSample]
            out = []
            for s in preds:
                # s.pred_sem_seg.data: [1,H,W] int64；若是 logits，请按需要取 argmax
                pred = s.pred_sem_seg.data
                if isinstance(pred, torch.Tensor) and pred.dim() == 3 and pred.size(0) == 1:
                    pred = pred.squeeze(0)
                elif isinstance(pred, torch.Tensor) and pred.dim() == 4:
                    pred = pred.argmax(dim=1).squeeze(0)

                gt = None
                if hasattr(s, 'gt_sem_seg') and hasattr(s.gt_sem_seg, 'data'):
                    gt = s.gt_sem_seg.data
                    if isinstance(gt, torch.Tensor) and gt.dim() == 3 and gt.size(0) == 1:
                        gt = gt.squeeze(0)

                # 你的 metrics.py 期望 [(pred, gt), ...]
                out.append((pred.cpu().long(), gt.cpu().long() if isinstance(gt, torch.Tensor) else None))
            return out

        # 2) 老接口：逐样本 forward_test
        img, pack = self._get_old_api(data_batch)
        if img is None:
            print('val_step: no valid inputs')
            return []
        B = img.size(0)
        metas = self._unwrap_metas(pack.get('img_metas', None), B, like_tensor=img)
        gt_list = self._unwrap_gt(pack.get('gt', None), B)

        results = []
        for i in range(B):
            img_i = [img[i]]                      # forward_test 约定：list[Tensor]
            meta_i = [[metas[i]]]                 # 约定：list[list[dict]]

            res = self.model.forward_test(img_i, img_metas=meta_i)

            # res 可能是 list[np.ndarray] / list[Tensor] / list[SegDataSample]
            if isinstance(res, list) and len(res) > 0:
                r0 = res[0]
                if isinstance(r0, BaseDataElement) and hasattr(r0, 'pred_sem_seg'):
                    pred = r0.pred_sem_seg.data
                    if isinstance(pred, torch.Tensor) and pred.dim() == 3 and pred.size(0) == 1:
                        pred = pred.squeeze(0)
                    elif isinstance(pred, torch.Tensor) and pred.dim() == 4:
                        pred = pred.argmax(dim=1).squeeze(0)
                else:
                    # numpy(H,W) 或 Tensor(H,W)
                    if hasattr(r0, 'cpu'):
                        pred = r0
                    else:
                        import numpy as np
                        pred = torch.from_numpy(r0)
                    if pred.dim() == 3 and pred.size(0) == 1:
                        pred = pred.squeeze(0)
                pred = pred.cpu().long()
            else:
                # 返回空的情况：给一个安全兜底
                h = metas[i].get('img_shape', metas[i].get('ori_shape', (512, 512)))[0]
                w = metas[i].get('img_shape', metas[i].get('ori_shape', (512, 512)))[1]
                pred = torch.zeros((h, w), dtype=torch.long)

            gt_i = gt_list[i]
            if isinstance(gt_i, torch.Tensor) and gt_i.dim() == 3 and gt_i.size(0) == 1:
                gt_i = gt_i.squeeze(0)

            results.append((pred, gt_i.cpu().long() if isinstance(gt_i, torch.Tensor) else None))

        return results

    # -----------------------
    # 测试（与 val 相同）
    # -----------------------
    def test_step(self, data_batch, **kwargs):
        return self.val_step(data_batch, **kwargs)
