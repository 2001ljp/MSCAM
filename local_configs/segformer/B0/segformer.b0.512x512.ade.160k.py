_base_ = [
    '../../_base_/models/segformer.py',
    '../../_base_/datasets/rice_voc.py',
    '../../_base_/default_runtime.py',
    '../../_base_/schedules/schedule_160k_adamw.py'
]

# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
find_unused_parameters = True
model = dict(
    type='EncoderDecoder',
    pretrained='pretrained/mit_b0.pth',
    backbone=dict(
        type='mit_b0',
        style='pytorch'),
    decode_head=dict(
        type='SegFormerHead',
        in_channels=[32, 64, 160, 256],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=128,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=norm_cfg,
        align_corners=False,
        decoder_params=dict(embed_dim=256),
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    # model training and testing settings
    # train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# === 只保留必要的覆盖配置 ===
# 覆盖优化器配置
optim_wrapper = dict(
    _delete_=True,  # 覆盖基础配置
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,
        weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.)
        }
    )
)

# 学习率调度器 (新版格式替换lr_config)
param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=1.0,
        begin=0,
        end=160000,
        by_epoch=False,
        warmup='linear',
        warmup_iters=1500,
        warmup_ratio=1e-6
    )
]

data = dict(samples_per_gpu=2)
# 评估配置修改 - 使用新的评估器配置
# val_evaluator = dict(type='IoU', iou_metrics=['mIoU'])
# test_evaluator = val_evaluator  # 测试时使用相同的评估器