# yapf:disable
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        # dict(type='TensorboardLoggerHook')
    ])
# yapf:enable
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True

# === 添加以下内容 ===
# 评估器基准配置 (只在这里定义一次)
# val_evaluator = dict(type='IoU', iou_metrics=['mIoU'], ignore_index=255)
# test_evaluator = val_evaluator
# 默认钩子配置 (统一放在这里)
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(
        type='LoggerHook', 
        interval=50, 
        log_metric_by_epoch=False,
        custom_cfg=dict(iter_based_display=True)
    ),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=4000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

# 添加可视化后端配置
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='Visualizer',
    vis_backends=vis_backends,
    name='visualizer'
)