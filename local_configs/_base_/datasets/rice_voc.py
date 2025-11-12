# dataset settings
dataset_type = 'CustomDataset'           # ← 改这里
data_root = 'D:/LJP_works/Image segmentation/AISOA118/Rice-Leaf-Disease-Segmentation-Dataset-Code-master/RICE/VOC2012'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (512, 512)

# 新增：二分类（背景=0，前景=1）
classes = ('background', 'lesion')       # 二分类
palette = [(0, 0, 0), (0, 255, 0)]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),  # 关键：不减一
    dict(type='Resize', img_scale=(2048, 512), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),  # 忽略=255
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

# 验证管道 - 需要标注数据
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),  # 验证时需要标注
    dict(type='AlignedResize', img_scale=(2048, 512), keep_ratio=True, size_divisor=32),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),  # 验证时需要标注
]


# 测试管道 - 不需要标注数据
test_pipeline = [
    dict(type='LoadImageFromFile'),
    # 删除 LoadAnnotations
    dict(
        type='MultiScaleFlipAug',
        img_scale=(2048, 512),
        flip=False,
        transforms=[
            dict(type='AlignedResize', keep_ratio=True, size_divisor=32),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),  # 测试时只需要图像
        ])
]

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/train.txt',
        img_suffix='.jpg',          # 新增
        seg_map_suffix='.png',      # 新增
        pipeline=train_pipeline,
        classes=classes, palette=palette),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/val.txt',
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=val_pipeline,  # 验证集使用 val_pipeline
        classes=classes, palette=palette,
        test_mode=False),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/val.txt',  # 如有 test.txt 请改这里
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=test_pipeline,  # 测试集使用 test_pipeline
        classes=classes, palette=palette,
        test_mode=True))



'''
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),  # 验证时需要标注
    dict(
        type='MultiScaleFlipAug',
        img_scale=(2048, 512),
        flip=False,
        transforms=[
            dict(type='AlignedResize', keep_ratio=True, size_divisor=32),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img', 'gt_semantic_seg']),  # 验证时需要标注
        ])
]
'''