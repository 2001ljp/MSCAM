# 优化的余弦退火 + 预热学习率策略
# 基于训练日志分析结果进行优化
# 
# 主要改进：
# 1. 提高初始学习率
# 2. 缩短预热阶段
# 3. 优化余弦退火参数
# 4. 增加最小学习率

# 优化器配置
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0002,              # 提高初始学习率（从0.0001提升到0.0002）
        weight_decay=0.01,      # 权重衰减
        betas=(0.9, 0.999)      # AdamW参数
    ),
    paramwise_cfg=dict(
        custom_keys=dict(
            head=dict(lr_mult=10.0),        # 解码头使用10倍学习率
            norm=dict(decay_mult=0.0),      # 归一化层不进行权重衰减
            pos_block=dict(decay_mult=0.0), # 位置编码不进行权重衰减
        )
    )
)

# 优化的余弦退火 + 预热学习率策略
param_scheduler = [
    # 阶段1：预热阶段 (0 -> 800 iterations) - 缩短预热时间
    # 学习率从 initial_lr * 0.01 线性增长到 initial_lr
    dict(
        type='LinearLR',
        start_factor=0.01,       # 起始因子：learning_rate * 0.01 (提高起始学习率)
        end_factor=1.0,          # 结束因子：learning_rate * 1.0
        begin=0,                 # 开始迭代次数
        end=800,                 # 结束迭代次数 (缩短预热时间)
        by_epoch=False,          # 按迭代计算，不按epoch
        verbose=False            # 不打印详细信息
    ),
    
    # 阶段2：余弦退火阶段 (800 -> 39800 iterations)
    # 学习率按余弦函数从 initial_lr 平滑下降到 eta_min
    dict(
        type='CosineAnnealingLR',
        T_max=39000,             # 余弦周期长度 (39800 - 800)
        eta_min=5e-6,           # 降低最小学习率，支持更长训练（从1e-5降到5e-6）
        begin=800,               # 开始迭代次数
        end=39800,               # 结束迭代次数
        by_epoch=False,          # 按迭代计算，不按epoch
        verbose=False            # 不打印详细信息
    )
]

# 训练循环配置（新版本MMSegmentation格式）
# 注意：train_cfg 和 test_cfg 已在模型配置中定义，这里不需要重复定义
# train_cfg 和 test_cfg 应该在模型配置文件中定义，避免冲突

# 优化说明：
# 1. 初始学习率从0.0001提升到0.0002，提供更强的学习能力
# 2. 预热时间从1500次迭代缩短到800次迭代，减少预热阶段
# 3. 起始因子从0.001提升到0.01，避免学习率过低
# 4. 最小学习率设为5e-6，支持更长训练时间
# 5. 配合早停patience=25，允许更充分的训练

# 预期效果：
# - 更快的收敛速度
# - 更稳定的训练过程
# - 更好的最终性能
# - 支持更长训练时间以获得更好结果
