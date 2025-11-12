_base_ = [
    '../../_base_/models/segformer.py',
    '../../_base_/datasets/rice_voc.py',
    '../../_base_/default_runtime.py',
    # 使用优化的CosineAnnealingLR + Warmup学习率策略（基于之前训练结果优化）
    '../../_base_/schedules/schedule_160k_cosine_optimized.py'
    # 备选：OneCycleLR策略
    # '../../_base_/schedules/schedule_160k_onecycle.py'
    # 原始学习率策略（已弃用，存在训练不稳定问题）
    # '../../_base_/schedules/schedule_160k_adamw.py'
]

# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
find_unused_parameters = True
model = dict(
    type='EncoderDecoder',
    pretrained='pretrained/mit_b1.pth',
    backbone=dict(
        type='mit_b1',
        style='pytorch'),
    decode_head=dict(
        type='SegFormerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=128,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=norm_cfg,
        align_corners=False,
        decoder_params=dict(embed_dim=256),
        # 原始损失函数配置（保留作为注释）
        # loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)
        
        # 新的损失函数配置 - Unified Focal Loss（当前使用，推荐用于水稻病害分割）
        loss_decode=dict(
            type='UnifiedFocalLoss',
            alpha=0.6,      # Dice损失权重
            gamma=2.0,      # Focal参数
            delta=0.5,      # 平衡参数
            ignore_index=255,
            loss_weight=1.0
        )
        
        # 可选：SPix-WCE损失（基于超像素的加权交叉熵）
        # loss_decode=dict(
        #     type='SPixWCELoss',
        #     num_classes=2,
        #     sp_weight=0.3,
        #     class_weights=[0.1, 0.9],  # 背景:病斑权重
        #     loss_weight=1.0
        # )
        
        # 可选：组合损失（Unified Focal Loss + Boundary Loss）
        # loss_decode=[
        #     dict(type='UnifiedFocalLoss', alpha=0.6, gamma=2.0, loss_weight=0.7),
        #     dict(type='BoundaryLoss', boundary_weight=1.0, loss_weight=0.3)
        # ]
        
        # 可选：改进的CrossEntropyLoss（带类别权重）
        # loss_decode=dict(
        #     type='CrossEntropyLoss',
        #     use_sigmoid=False,
        #     loss_weight=1.0,
        #     class_weight=[0.1, 0.9]  # 背景:病斑权重
        # )
        ))

# 优化器配置（已移至新的学习率策略文件中）
# 原始优化器配置（保留作为注释）
# optim_wrapper = dict(
#     type='OptimWrapper',
#     optimizer=dict(type='AdamW', lr=1e-04, weight_decay=0.01, betas=(0.9, 0.999)),
#     paramwise_cfg=dict(
#         custom_keys=dict(
#             head=dict(lr_mult=10.0),
#             norm=dict(decay_mult=0.0),
#             pos_block=dict(decay_mult=0.0),
#         )
#     ),
# )
# 如文件里还有独立的 optimizer=dict(..., paramwise_cfg=...), 请删除其中的 paramwise_cfg 或整段 optimizer
'''
optimizer = dict(_delete_=True, type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01,
                 paramwise_cfg=dict(custom_keys={'pos_block': dict(decay_mult=0.),
                                                 'norm': dict(decay_mult=0.),
                                                 'head': dict(lr_mult=10.)
                                                 }))
'''
lr_config = dict(_delete_=True, policy='poly',
                 warmup='linear',
                 warmup_iters=1500,
                 warmup_ratio=1e-6,
                 power=1.0, min_lr=0.0, by_epoch=False)


data = dict(samples_per_gpu=2)

# 删除这行（老式写法会与新式并存导致混乱）
# evaluation = dict(interval=16000, metric='mIoU')
evaluation = None
# 新增：两个评估器并存，使用不同前缀
val_evaluator = dict(
    metrics=[
        dict(type='IoUMetric', iou_metrics=['mIoU'], prefix='val'),
        dict(type='SegmentationMetrics', metrics=['mIoU'], prefix='custom')
    ]
)