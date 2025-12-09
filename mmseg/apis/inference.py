import matplotlib.pyplot as plt
import mmcv
import torch

try:
    from mmcv.parallel import collate, scatter
except ImportError:
    import warnings

    from torch.utils.data._utils.collate import default_collate
    from mmengine.structures import BaseDataElement
    
    warnings.warn(
        'mmcv.parallel is unavailable. Falling back to a limited scatter '
        'implementation which supports only single-device inference.',
        RuntimeWarning)
    
    def collate(batch, samples_per_gpu=1):
        """自定义 collate，等价于 mmcv DataContainer(cpu_only=True) 的行为"""
        def _extract(obj):
            if isinstance(obj, BaseDataElement):
                return _extract(obj.data)
            if isinstance(obj, dict):
                return {k: _extract(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)(_extract(v) for v in obj)
            return obj

        processed = [_extract(item) for item in batch]

        if isinstance(processed[0], dict):
            collated = {}
            for key in processed[0]:
                values = [item[key] for item in processed]
                if key == 'img_metas':
                    collated[key] = values  # 保持原始 list 结构，避免被 default_collate 改写
                else:
                    collated[key] = default_collate(values)
            return collated

        return default_collate(processed)

    def scatter(data, devices):
        """轻量级 scatter 适配，用于单卡推理."""
        # 仅支持单 GPU 推理场景，与 mmcv.scatter 接口保持兼容
        if len(devices) != 1:
            raise RuntimeError('Fallback scatter only supports single-device inference')
        device = devices[0]
        def _to_device(x):
            if isinstance(x, torch.Tensor):
                return x.to(device)
            return x
        return [_apply_to_collection(data, _to_device)]

    def _apply_to_collection(obj, func):
        if isinstance(obj, dict):
            return {k: _apply_to_collection(v, func) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(_apply_to_collection(v, func) for v in obj)
        return func(obj)

# 兼容性修复：MMCV 2.0+ 使用 mmengine.runner
try:
    from mmengine.runner import load_checkpoint
except ImportError:
    from mmcv.runner import load_checkpoint

try:
    from mmengine.config import Config as MMEngineConfig
except ImportError:
    MMEngineConfig = None

try:
    from mmcv import Config as MMCVConfig
except ImportError:
    MMCVConfig = None

CONFIG_CLASSES = tuple(
    cls for cls in (MMEngineConfig, MMCVConfig) if cls is not None)

from mmseg.datasets.pipelines import Compose
from mmseg.models import build_segmentor


def init_segmentor(config, checkpoint=None, device='cuda:0'):
    if isinstance(config, str):
        if not CONFIG_CLASSES:
            raise ImportError(
                'Neither mmengine nor mmcv Config is available. Please install '
                'mmengine>=0.7 or mmcv<2.0 to load config files.'
            )
        for cfg_cls in CONFIG_CLASSES:
            try:
                config = cfg_cls.fromfile(config)
                break
            except Exception:
                continue
        else:
            raise RuntimeError('Failed to parse config file with available Config classes.')
    elif CONFIG_CLASSES and isinstance(config, CONFIG_CLASSES):
        pass
    else:
        cls_names = ', '.join(cls.__name__ for cls in CONFIG_CLASSES) or 'Config'
        raise TypeError(f'config must be a filename or one of {cls_names}, '
                        f'but got {type(config)}')
    config.model.pretrained = None
    config.model.train_cfg = None
    model = build_segmentor(config.model, test_cfg=config.get('test_cfg'))
    if checkpoint is not None:
        checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
        # 尝试从 checkpoint meta 中获取 CLASSES 和 PALETTE
        # 如果不存在，则从配置文件中构建数据集来获取
        if 'meta' in checkpoint and 'CLASSES' in checkpoint['meta']:
            model.CLASSES = checkpoint['meta']['CLASSES']
            model.PALETTE = checkpoint['meta'].get('PALETTE', None)
        else:
            # 从配置文件中构建数据集来获取 CLASSES 和 PALETTE
            try:
                from mmseg.datasets import build_dataset
                # 优先使用 test 数据集，如果没有则使用 train 数据集
                if hasattr(config.data, 'test') and config.data.test is not None:
                    dataset = build_dataset(config.data.test)
                elif hasattr(config.data, 'train') and config.data.train is not None:
                    dataset = build_dataset(config.data.train)
                elif hasattr(config.data, 'val') and config.data.val is not None:
                    dataset = build_dataset(config.data.val)
                else:
                    raise ValueError('No dataset configuration found in config file.')
                model.CLASSES = dataset.CLASSES
                model.PALETTE = dataset.PALETTE
            except Exception as e:
                import warnings
                warnings.warn(
                    f'Failed to get CLASSES and PALETTE from dataset: {e}. '
                    'Using default values. You may need to set model.CLASSES and '
                    'model.PALETTE manually.',
                    UserWarning
                )
                # 如果都失败了，尝试从配置中获取
                if hasattr(config, 'classes'):
                    model.CLASSES = config.classes
                if hasattr(config, 'palette'):
                    model.PALETTE = config.palette
    model.cfg = config  # save the config in the model for convenience
    model.to(device)
    model.eval()
    return model


class LoadImage:
    """A simple pipeline to load image."""

    def __call__(self, results):

        if isinstance(results['img'], str):
            results['filename'] = results['img']
            results['ori_filename'] = results['img']
        else:
            results['filename'] = None
            results['ori_filename'] = None
        img = mmcv.imread(results['img'])
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        return results


def inference_segmentor(model, img):
    cfg = model.cfg
    device = next(model.parameters()).device  # model device
    # build the data pipeline
    test_pipeline = [LoadImage()] + cfg.data.test.pipeline[1:]
    test_pipeline = Compose(test_pipeline)
    # prepare data
    data = dict(img=img)
    data = test_pipeline(data)
    data = collate([data], samples_per_gpu=1)
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        data = scatter(data, [device])[0]
    else:
        data['img_metas'] = [i.data[0] for i in data['img_metas']]

    # forward the model
    with torch.no_grad():
        result = model(return_loss=False, rescale=True, **data)
    return result


def show_result_pyplot(model, img, result, palette=None, fig_size=(15, 10), out_file=None):

    if hasattr(model, 'module'):
        model = model.module
    img = model.show_result(img, result, palette=palette, show=False, out_file=out_file)
    plt.figure(figsize=fig_size)
    plt.imshow(mmcv.bgr2rgb(img))
    plt.show()
