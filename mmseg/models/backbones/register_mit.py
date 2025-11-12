# mmseg/models/backbones/register_mit.py
from mmengine.registry import MODELS
from mmseg.registry import BACKBONES
from .mix_transformer import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5

# 显式注册所有 MIT 模型到 MODELS 注册表
MODELS.register_module(name='mit_b0', module=mit_b0, force=True)
MODELS.register_module(name='mit_b1', module=mit_b1, force=True)
MODELS.register_module(name='mit_b2', module=mit_b2, force=True)
MODELS.register_module(name='mit_b3', module=mit_b3, force=True)
MODELS.register_module(name='mit_b4', module=mit_b4, force=True)
MODELS.register_module(name='mit_b5', module=mit_b5, force=True)

# 确保在MODELS和BACKBONES中都注册了模型
BACKBONES.register_module(name='mit_b0', module=mit_b0, force=True)