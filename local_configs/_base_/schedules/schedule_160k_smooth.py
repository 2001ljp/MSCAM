# 平滑训练学习率策略
# 解决模型拟合过快、训练曲线不平滑的问题
# 
# 主要改进：
# 1. 降低初始学习率，使训练更稳定
# 2. 延长预热阶段，让模型逐步适应
# 3. 使用更温和的余弦退火
# 4. 增加梯度裁剪，防止梯度爆炸

# 优化器配置
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.00005,             # 大幅降低初始学习率（从0.0002降到0.00005）
        weight_decay=0.01,      # 权重衰减
        betas=(0.9, 0.999)      # AdamW参数
    ),
    paramwise_cfg=dict(
        custom_keys=dict(
            head=dict(lr_mult=5.0),         # 降低解码头学习率倍数（从10降到5）
            norm=dict(decay_mult=0.0),      # 归一化层不进行权重衰减
            pos_block=dict(decay_mult=0.0), # 位置编码不进行权重衰减
        )
    ),
    # 添加梯度裁剪，防止梯度爆炸
    clip_grad=dict(max_norm=1.0, norm_type=2)
)

# 平滑的余弦退火 + 延长预热学习率策略
param_scheduler = [
    # 阶段1：延长预热阶段 (0 -> 2000 iterations) - 延长预热时间
    # 学习率从 initial_lr * 0.1 线性增长到 initial_lr
    dict(
        type='LinearLR',
        start_factor=0.1,        # 起始因子：learning_rate * 0.1 (更温和的起始)
        end_factor=1.0,          # 结束因子：learning_rate * 1.0
        begin=0,                 # 开始迭代次数
        end=2000,                # 结束迭代次数 (延长预热时间)
        by_epoch=False,          # 按迭代计算，不按epoch
        verbose=False            # 不打印详细信息
    ),
    
    # 阶段2：温和的余弦退火阶段 (2000 -> 39800 iterations)
    # 学习率按余弦函数从 initial_lr 平滑下降到 eta_min
    dict(
        type='CosineAnnealingLR',
        T_max=37800,             # 余弦周期长度 (39800 - 2000)
        eta_min=1e-6,           # 最小学习率（保持较小值）
        begin=2000,              # 开始迭代次数
        end=39800,               # 结束迭代次数
        by_epoch=False,          # 按迭代计算，不按epoch
        verbose=False            # 不打印详细信息
    )
]

# 训练循环配置
runner = dict(
    type='IterBasedRunner',
    max_iters=39800             # 总训练迭代次数
)

# 评估配置
evaluation = dict(
    interval=199,               # 每199个iteration评估一次
    metric='mIoU',
    save_best='mIoU'            # 保存最佳mIoU模型
)

# 检查点配置
checkpoint_config = dict(
    by_epoch=False,
    interval=3980,              # 每3980个iteration保存一次检查点
    max_keep_ckpts=3            # 最多保存3个检查点
)
