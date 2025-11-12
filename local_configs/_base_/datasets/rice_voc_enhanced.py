# 增强的水稻病害数据集配置
# 增加更多数据增强，提高模型泛化能力，使训练更平滑

# dataset settings
dataset_type = 'CustomDataset'
data_root = 'D:/LJP_works/Image segmentation/AISOA118/Rice-Leaf-Disease-Segmentation-Dataset-Code-master/RICE/VOC2012'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
img_scale = (512, 512)
crop_size = (512, 512)

# 二分类（背景=0，前景=1）
classes = ('background', 'lesion')
palette = [(0, 0, 0), (0, 255, 0)]

# 增强的训练数据管道
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    
    # 基础几何变换
    dict(type='Resize', img_scale=(2048, 512), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    
    # 颜色和光照增强（只保留标准支持的方法）
    dict(type='PhotoMetricDistortion'),
    
    # 标准化和格式化
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

# 验证管道 - 需要标注数据
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='AlignedResize', img_scale=(2048, 512), keep_ratio=True, size_divisor=32),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

# 测试数据管道（保持简单）
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(2048, 512),
        flip=False,
        transforms=[
            dict(type='AlignedResize', keep_ratio=True, size_divisor=32),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

# 数据集配置
data = dict(
    samples_per_gpu=2,          # 保持较小的batch size，提高稳定性
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/train.txt',
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=train_pipeline,
        classes=classes, 
        palette=palette),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/val.txt',
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=val_pipeline,
        classes=classes, 
        palette=palette,
        test_mode=False),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/val.txt',
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=test_pipeline,
        classes=classes, 
        palette=palette,
        test_mode=True))
