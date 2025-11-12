import copy
import torch
from mmengine.structures import BaseDataElement
from mmengine.model import BaseModel

# 兼容新老 mmseg 结构体
try:
    from mmseg.structures import SegDataSample, PixelData
except Exception:
    class PixelData:
        def __init__(self, data=None):
            self.data = data
    class SegDataSample:
        pass

class ModelWrapper(BaseModel):
    """模型包装器，使旧版模型兼容新版MMEngine"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def _convert_metas(self, metas):
        """统一处理元数据格式转换"""
        if not isinstance(metas, (list, tuple)):
            return metas
        if not metas or not isinstance(metas[0], BaseDataElement):
            return metas
        converted = []
        for meta in metas:
            meta_dict = {}
            if hasattr(meta, 'metainfo') and meta.metainfo:
                meta_dict.update(meta.metainfo)
            for key in ['ori_shape', 'img_shape', 'pad_shape', 'scale_factor', 'flip']:
                if hasattr(meta, key):
                    meta_dict[key] = getattr(meta, key)
            if 'ori_shape' not in meta_dict and 'img_shape' in meta_dict:
                meta_dict['ori_shape'] = meta_dict['img_shape']
            converted.append(meta_dict)
        return converted

    def _extract_tensor(self, elements):
        """从BaseDataElement或其列表中提取张量"""
        if isinstance(elements, torch.Tensor):
            return elements
        if isinstance(elements, BaseDataElement):
            if hasattr(elements, 'data'):
                return elements.data
            if hasattr(elements, 'tensor'):
                return elements.tensor
            for attr_name in dir(elements):
                if attr_name.startswith('_'):
                    continue
                attr = getattr(elements, attr_name)
                if isinstance(attr, torch.Tensor):
                    return attr
            return elements
        if isinstance(elements, (list, tuple)):
            if len(elements) == 0:
                return elements
            if isinstance(elements[0], BaseDataElement):
                tensors = []
                for elem in elements:
                    tensor = None
                    if hasattr(elem, 'data'):
                        tensor = elem.data
                    elif hasattr(elem, 'tensor'):
                        tensor = elem.tensor
                    else:
                        for attr_name in dir(elem):
                            if attr_name.startswith('_'):
                                continue
                            attr = getattr(elem, attr_name)
                            if isinstance(attr, torch.Tensor):
                                tensor = attr
                                break
                    if tensor is None:
                        raise ValueError("无法从BaseDataElement中提取张量数据")
                    tensors.append(tensor)
                if len(tensors) == 1:
                    return tensors[0]
                # 统一 dtype/shape 后再堆叠，若失败给出更清晰的报错而不是返回 list
                try:
                    # 尝试将 [1,H,W] 统一到相同 dtype 与 device
                    base_dtype = tensors[0].dtype
                    base_device = tensors[0].device
                    base_shape = tuple(tensors[0].shape)
                    normed = []
                    for t in tensors:
                        tt = t
                        if not isinstance(tt, torch.Tensor):
                            tt = torch.as_tensor(tt)
                        if tt.dim() == 2:
                            tt = tt.unsqueeze(0)
                        if tuple(tt.shape) != base_shape:
                            raise RuntimeError(f"batch 内标注尺寸不一致: {tuple(tt.shape)} vs {base_shape}")
                        if tt.dtype != base_dtype:
                            tt = tt.to(dtype=base_dtype)
                        if tt.device != base_device:
                            tt = tt.to(device=base_device)
                        normed.append(tt)
                    return torch.stack(normed, dim=0)
                except Exception as e:
                    raise RuntimeError(f"无法将标注/输入堆叠为批次：{str(e)}。"
                                       f"请检查该批次样本的尺寸一致性与标注有效性（是否缺失或后缀不匹配）。")
            return elements
        return elements

    def forward(self, *args, **kwargs):
        """处理预测/验证模式"""
        if 'mode' in kwargs and kwargs['mode'] in ('predict', 'val', 'tensor'):
            _ = kwargs.pop('mode')

            # 提取图像与元数据
            imgs = kwargs.get('inputs') or kwargs.get('img') or kwargs.get('imgs')
            img_metas = kwargs.get('data_samples') or kwargs.get('img_metas') or kwargs.get('img_meta')
            if imgs is None and len(args) >= 1:
                imgs = args[0]
            if img_metas is None and len(args) >= 2:
                img_metas = args[1]

            # 规范 imgs -> [N,C,H,W]
            imgs = self._extract_tensor(imgs)
            device = next(self.model.parameters()).device

            batch_tensor = None
            if isinstance(imgs, torch.Tensor):
                if imgs.dim() == 4:
                    batch_tensor = imgs.to(device)
                elif imgs.dim() == 3:
                    batch_tensor = imgs.unsqueeze(0).to(device)
            elif isinstance(imgs, (list, tuple)):
                tensors = []
                for x in imgs:
                    x = self._extract_tensor(x)
                    if isinstance(x, torch.Tensor):
                        if x.dim() == 3:
                            tensors.append(x)
                        elif x.dim() == 4 and x.size(0) == 1:
                            tensors.append(x.squeeze(0))
                if len(tensors) > 0:
                    try:
                        batch_tensor = torch.stack(tensors, dim=0).to(device)
                    except Exception:
                        batch_tensor = tensors[0].unsqueeze(0).to(device)

            if batch_tensor is None:
                return []

            # 规范 img_metas -> list[list[dict]]，长度与 N 对齐
            def _to_plain_dict(m):
                if isinstance(m, dict):
                    d = m.copy()
                elif hasattr(m, 'data') and isinstance(getattr(m, 'data', None), dict):
                    d = m.data.copy()
                else:
                    d = dict(getattr(m, 'metainfo', {}) or {})
                    for k in ['ori_shape', 'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction']:
                        if hasattr(m, k):
                            d[k] = getattr(m, k)
                if 'img_shape' in d and 'ori_shape' not in d:
                    d['ori_shape'] = d['img_shape']
                d.setdefault('flip', False)
                d.setdefault('flip_direction', None)
                return d

            N = batch_tensor.size(0)
            if img_metas is None:
                h, w = tuple(batch_tensor.shape[-2:])
                meta = {'ori_shape': (h, w), 'img_shape': (h, w), 'pad_shape': (h, w),
                        'scale_factor': 1.0, 'flip': False, 'flip_direction': None}
                img_metas_nested = [[meta] * N]
            else:
                if isinstance(img_metas, (list, tuple)):
                    if len(img_metas) > 0 and isinstance(img_metas[0], (list, tuple)):
                        inner = [_to_plain_dict(m) for m in img_metas[0]]
                        if len(inner) != N:
                            inner = inner * N if len(inner) == 1 else inner[:N]
                        img_metas_nested = [inner]
                    else:
                        inner = [_to_plain_dict(m) for m in img_metas]
                        if len(inner) != N:
                            inner = inner * N if len(inner) == 1 else inner[:N]
                        img_metas_nested = [inner]
                else:
                    md = _to_plain_dict(img_metas)
                    img_metas_nested = [[md] * N]

            compat_kwargs = {k: v for k, v in kwargs.items()
                             if k not in ('inputs', 'data_samples', 'img', 'imgs', 'img_meta', 'img_metas')}
            return self.model.forward_test([batch_tensor], img_metas=img_metas_nested, **compat_kwargs)

        return self.model(*args, **kwargs)

    def train_step(self, data_batch, optim_wrapper):
        """处理训练模式"""
        batch = copy.deepcopy(data_batch)
        if 'img' in batch:
            batch['img'] = self._extract_tensor(batch['img'])
            device = next(self.model.parameters()).device
            if isinstance(batch['img'], torch.Tensor):
                batch['img'] = batch['img'].to(device)
        if 'gt_semantic_seg' in batch:
            batch['gt_semantic_seg'] = self._extract_tensor(batch['gt_semantic_seg'])
            device = next(self.model.parameters()).device
            if isinstance(batch['gt_semantic_seg'], torch.Tensor):
                batch['gt_semantic_seg'] = batch['gt_semantic_seg'].to(device)
        if 'img_metas' in batch:
            batch['img_metas'] = self._convert_metas(batch['img_metas'])
            batch.pop('img_meta', None)
        elif 'img_meta' in batch:
            batch['img_metas'] = self._convert_metas(batch['img_meta'])
            batch.pop('img_meta', None)

        try:
            return self.model.train_step(batch, optim_wrapper.optimizer)
        except (TypeError, AttributeError):
            try:
                img = batch.pop('img')
                device = next(self.model.parameters()).device
                if isinstance(img, torch.Tensor):
                    img = img.to(device)
                img_metas = batch.pop('img_metas', None)
                batch.pop('img_meta', None)
                if hasattr(self.model, 'forward_train'):
                    losses = self.model.forward_train(img, img_metas, **batch)
                else:
                    losses = self.model(img=img, img_metas=img_metas, return_loss=True, **batch)
                if isinstance(losses, dict):
                    total_loss = sum(loss for name, loss in losses.items()
                                     if isinstance(loss, torch.Tensor) and 'loss' in name)
                    optim_wrapper.update_params(total_loss)
                else:
                    optim_wrapper.update_params(losses)
                return losses
            except Exception as e:
                import traceback
                print(f"训练步骤错误: {e}")
                print(f"数据批次内容: {list(batch.keys())}")
                print(traceback.format_exc())
                raise

    def val_step(self, data, **kwargs):
        """验证步骤（按批调用 forward_test，符合老接口需要的 [N,C,H,W]）"""
        if isinstance(data, dict):
            imgs = data.get('inputs') or data.get('img')
            img_metas = data.get('data_samples') or data.get('img_metas') or data.get('img_meta')
        else:
            imgs = data[0]
            img_metas = data[1] if len(data) > 1 else None

        imgs = self._extract_tensor(imgs)
        device = next(self.model.parameters()).device

        batch_tensor = None
        if isinstance(imgs, torch.Tensor):
            if imgs.dim() == 4:
                batch_tensor = imgs.to(device)
            elif imgs.dim() == 3:
                batch_tensor = imgs.unsqueeze(0).to(device)
        elif isinstance(imgs, (list, tuple)):
            tensors = []
            for x in imgs:
                x = self._extract_tensor(x)
                if isinstance(x, torch.Tensor):
                    if x.dim() == 3:
                        tensors.append(x)
                    elif x.dim() == 4 and x.size(0) == 1:
                        tensors.append(x.squeeze(0))
            if len(tensors) > 0:
                try:
                    batch_tensor = torch.stack(tensors, dim=0).to(device)
                except Exception:
                    batch_tensor = tensors[0].unsqueeze(0).to(device)

        if batch_tensor is None:
            print('val_step: no valid inputs')
            return []

        # 提取 batch 对齐的 GT
        gt_list = []
        try:
            N = batch_tensor.size(0)
            if isinstance(data, dict):
                ds = data.get('data_samples', None)
                if isinstance(ds, (list, tuple)) and len(ds) > 0:
                    for i in range(min(len(ds), N)):
                        dsi = ds[i]
                        gt_tensor = None
                        if hasattr(dsi, 'gt_sem_seg') and hasattr(dsi.gt_sem_seg, 'data'):
                            gt_tensor = dsi.gt_sem_seg.data
                        if isinstance(gt_tensor, torch.Tensor):
                            if gt_tensor.dim() == 3:
                                gt_tensor = gt_tensor.unsqueeze(0)
                            gt_list.append(gt_tensor.detach().to(device))
                        else:
                            gt_list.append(None)
                elif 'gt_semantic_seg' in data:
                    gtt = self._extract_tensor(data['gt_semantic_seg'])
                    if isinstance(gtt, torch.Tensor):
                        if gtt.dim() == 3:
                            gtt = gtt.unsqueeze(1)
                        for i in range(min(gtt.size(0), N)):
                            gt_list.append(gtt[i].detach().to(device))
                    else:
                        gt_list = [None] * N
                else:
                    gt_list = [None] * N
            else:
                gt_list = [None] * batch_tensor.size(0)
        except Exception:
            gt_list = [None] * batch_tensor.size(0)

        # 规范 img_metas
        def _to_plain_dict(m):
            if isinstance(m, dict):
                d = m.copy()
            elif hasattr(m, 'data') and isinstance(m.data, dict):
                d = m.data.copy()
            else:
                d = dict(getattr(m, 'metainfo', {}) or {})
                for k in ['ori_shape', 'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction']:
                    if hasattr(m, k):
                        d[k] = getattr(m, k)
            if 'img_shape' in d and 'ori_shape' not in d:
                d['ori_shape'] = d['img_shape']
            d.setdefault('flip', False)
            d.setdefault('flip_direction', None)
            return d

        N = batch_tensor.size(0)
        if img_metas is None:
            h, w = tuple(batch_tensor.shape[-2:])
            meta = {'ori_shape': (h, w), 'img_shape': (h, w), 'pad_shape': (h, w),
                    'scale_factor': 1.0, 'flip': False, 'flip_direction': None}
            img_metas_nested = [[meta] * N]
        else:
            if isinstance(img_metas, (list, tuple)):
                if len(img_metas) > 0 and isinstance(img_metas[0], (list, tuple)):
                    inner = [_to_plain_dict(m) for m in img_metas[0]]
                    if len(inner) != N:
                        inner = inner * N if len(inner) == 1 else inner[:N]
                    img_metas_nested = [inner]
                else:
                    inner = [_to_plain_dict(m) for m in img_metas]
                    if len(inner) != N:
                        inner = inner * N if len(inner) == 1 else inner[:N]
                    img_metas_nested = [inner]
            else:
                md = _to_plain_dict(img_metas)
                img_metas_nested = [[md] * N]

        # 工具：将任意预测转为与 GT 尺寸一致的 [1,H,W] 整型标签图
        import numpy as np
        import torch.nn.functional as F

        def to_label_map(pred, gt=None):
            if not isinstance(pred, torch.Tensor):
                pred = torch.from_numpy(np.asarray(pred))
            pred = pred.detach().cpu()
            if pred.dim() == 4:
                if pred.size(1) > 1:
                    pred = pred.argmax(dim=1, keepdim=True)  # [N,1,H,W]
                pred = pred[0]  # [1,H,W]
            elif pred.dim() == 3:
                if pred.size(0) > 1:
                    pred = pred.argmax(dim=0, keepdim=True)  # [1,H,W]
                elif pred.size(0) == 1:
                    pred = pred
                else:
                    pred = pred.unsqueeze(0)
            elif pred.dim() == 2:
                pred = pred.unsqueeze(0)  # [1,H,W]
            else:
                return None
            if isinstance(gt, torch.Tensor):
                _, gh, gw = gt.shape
                ph, pw = pred.shape[-2:]
                if (ph, pw) != (gh, gw):
                    pred = F.interpolate(pred.float().unsqueeze(0), size=(gh, gw), mode='nearest').squeeze(0).long()
            return pred.long()

        def to_sample(item, i=0):
            gt = gt_list[i] if i < len(gt_list) else None
            pred_label = to_label_map(item, gt)
            if pred_label is None:
                return None
            sample = SegDataSample()
            sample.pred_sem_seg = PixelData(data=pred_label)
            if gt is not None:
                sample.gt_sem_seg = PixelData(data=gt.long())
            return sample

        # 调用 forward_test
        all_results = []
        res = self.model.forward_test([batch_tensor], img_metas=img_metas_nested)

        # 回退路径（仅当 forward_test 返回空时）
        if isinstance(res, list) and len(res) == 0:
            try:
                alt = self.model(img=[batch_tensor], img_metas=img_metas_nested, return_loss=False)
                if isinstance(alt, list) and len(alt) > 0:
                    for i, pred in enumerate(alt[:N]):
                        s = to_sample(pred, i)
                        if s is not None:
                            all_results.append(s)
            except Exception:
                pass
            if len(all_results) == 0:
                try:
                    seg_pred = self.model.encode_decode(batch_tensor, img_metas_nested[0])
                    if isinstance(seg_pred, torch.Tensor):
                        if seg_pred.dim() == 4:
                            seg_pred = seg_pred.argmax(dim=1)  # [N,H,W]
                        seg_pred = seg_pred.detach().cpu()
                        for i in range(seg_pred.size(0)):
                            s = to_sample(seg_pred[i].unsqueeze(0), i)
                            if s is not None:
                                all_results.append(s)
                except Exception:
                    pass
        else:
            if isinstance(res, list):
                for i, item in enumerate(res):
                    s = to_sample(item, i)
                    if s is not None:
                        all_results.append(s)
            elif res is not None:
                s = to_sample(res, 0)
                if s is not None:
                    all_results.append(s)

        # print('val_step outputs:', len(all_results))
        return all_results