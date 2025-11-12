_base_ = [
    '../../_base_/models/segformer.py',
    '../../_base_/datasets/rice_voc_enhanced.py',  # 使用增强的数据集配置
    '../../_base_/default_runtime.py',
    # 使用平滑训练学习率策略
    '../../_base_/schedules/schedule_160k_smooth.py'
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
        dropout_ratio=0.2,        # 增加dropout，提高正则化
        num_classes=2,
        norm_cfg=norm_cfg,
        align_corners=False,
        decoder_params=dict(embed_dim=256),
        
        # 使用更温和的损失函数配置
        loss_decode=dict(
            type='UnifiedFocalLoss',
            alpha=0.5,            # 降低Dice损失权重，使训练更平滑
            gamma=1.5,            # 降低Focal参数，减少对难样本的过度关注
            delta=0.3,            # 降低平衡参数
            ignore_index=255,
            loss_weight=1.0
        )
    ),
    
    # 添加辅助损失，提高训练稳定性
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=320,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4  # 辅助损失权重
        )
    ),
    
    # 训练配置
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

# 数据配置
data = dict(samples_per_gpu=2)

# 评估配置
evaluation = None
val_evaluator = dict(
    metrics=[
        dict(type='IoUMetric', iou_metrics=['mIoU'], prefix='val'),
        dict(type='SegmentationMetrics', metrics=['mIoU'], prefix='custom')
    ]
)

# 日志配置
log_config = dict(
    interval=50,  # 每50个iteration打印一次日志
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        dict(type='TensorboardLoggerHook', by_epoch=False),
    ]
)
