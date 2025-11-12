# 首先继承基础配置文件获取所有必要的配置
# _base_ = ['../../_base_/default_runtime.py']  # 确保继承运行时配置

# 训练循环配置 (新命名避免冲突)
# 注意: 这里使用了新的名称 runner_train_cfg, 避免与模型的 train_cfg 冲突
# optimizer
optimizer = dict(type='AdamW', lr=0.0002, weight_decay=0.0001)
optimizer_config = dict()
# learning policy
lr_config = dict(policy='poly', power=0.9, min_lr=0.0, by_epoch=False)
# runtime settings
runner = dict(type='IterBasedRunner', max_iters=39800)
checkpoint_config = dict(by_epoch=False, interval=3980)
evaluation = dict(interval=199, metric='mIoU')

# 删除以下内容或正确注释
# train_cfg = dict(...)
# val_cfg = dict(...)
# test_cfg = dict(...)

# 优化器配置 (不要使用 optimizer 和 optimizer_config)
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,            # 原始学习率
        weight_decay=0.01,     # 权重衰减
        betas=(0.9, 0.999)     # AdamW参数
    ),
    paramwise_cfg=dict(
        custom_keys=dict(
            head=dict(lr_mult=10.0),        # 解码头使用10倍学习率
            norm=dict(decay_mult=0.0),      # 归一化层不进行权重衰减
            pos_block=dict(decay_mult=0.0), # 位置编码不进行权重衰减
        )
    )
)

# 学习率策略 (使用新的param_scheduler)
param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=0.9,
        begin=0,
        end=39800,
        by_epoch=False
    )
]

# 注：不再包含 runner, checkpoint_config, evaluation 等配置
# 这些已经统一放在 default_runtime.py