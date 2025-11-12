# mmseg/registry.py
"""Registry for mmseg."""

from mmengine.registry import Registry

# 创建独立的注册表，不设置parent关系以避免冲突
DATASETS = Registry('dataset', scope='mmseg', locations=['mmseg.datasets'])
PIPELINES = Registry('pipeline', scope='mmseg', locations=['mmseg.datasets.pipelines'])
DATA_SAMPLERS = Registry('data sampler', scope='mmseg', locations=['mmseg.datasets.samplers'])

MODELS = Registry('model', scope='mmseg', locations=['mmseg.models'])
BACKBONES = Registry('backbone', scope='mmseg', locations=['mmseg.models.backbones'])
NECKS = Registry('neck', scope='mmseg', locations=['mmseg.models.necks'])
HEADS = Registry('head', scope='mmseg', locations=['mmseg.models.decode_heads'])
LOSSES = Registry('loss', scope='mmseg', locations=['mmseg.models.losses'])
SEGMENTORS = Registry('segmentor', scope='mmseg', locations=['mmseg.models.segmentors'])

# 评估相关注册表
METRICS = Registry('metric', scope='mmseg', locations=['mmseg.evaluation.metrics'])
EVALUATOR = Registry('evaluator', scope='mmseg', locations=['mmseg.evaluation'])

# 可视化相关注册表
VISUALIZERS = Registry('visualizer', scope='mmseg', locations=['mmseg.visualization'])
VISBACKENDS = Registry('vis_backend', scope='mmseg', locations=['mmseg.visualization.vis_backends'])

# 其他通用注册表
HOOKS = Registry('hook', scope='mmseg', locations=['mmseg.engine.hooks'])
LOOPS = Registry('loop', scope='mmseg', locations=['mmseg.engine.loops'])
RUNNERS = Registry('runner', scope='mmseg', locations=['mmseg.engine.runners'])
TASK_UTILS = Registry('task_util', scope='mmseg', locations=['mmseg.engine.task_utils'])
OPTIMIZERS = Registry('optimizer', scope='mmseg', locations=['mmseg.engine.optimizers'])
OPTIM_WRAPPERS = Registry('optim_wrapper', scope='mmseg', locations=['mmseg.engine.optimizers'])
PARAM_SCHEDULERS = Registry('param_scheduler', scope='mmseg', locations=['mmseg.engine.schedulers'])
TRANSFORMS = Registry('transform', scope='mmseg', locations=['mmseg.datasets.transforms'])

# 函数注册表
FUNCTIONS = Registry('function', scope='mmseg', locations=['mmseg.utils.functions'])