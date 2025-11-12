# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
find_unused_parameters = True
model = dict(
    type='EncoderDecoder',
    pretrained=None,
    backbone=dict(
        type='IMTRv21_5',
        style='pytorch'),
    decode_head=dict(
        type='SegFormerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=128,
        dropout_ratio=0.1,
        num_classes=19,
        norm_cfg=norm_cfg,
        align_corners=False,
        decoder_params=dict(),
        # 原始损失函数配置（保留作为注释）
        # loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)
        
        # 新的损失函数配置 - Unified Focal Loss（推荐用于水稻病害分割）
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
        ),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
