# OneCycleLR 学习率策略（2024年最新推荐）
# 专为图像分割任务设计，特别适合水稻病害分割
# 
# 策略特点：
# 1. 学习率从初始值快速上升到峰值，然后下降
# 2. 动量从高值下降到低值，然后上升
# 3. 能快速收敛并避免过拟合
# 4. 特别适合中等规模数据集和Transformer模型

# 优化器配置
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,              # 初始学习率（OneCycleLR会自动调整）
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

# OneCycleLR 学习率策略
param_scheduler = [
    dict(
        type='OneCycleLR',
        eta_max=0.001,          # 峰值学习率（初始学习率的10倍）
        total_steps=39800,      # 总训练步数
        pct_start=0.1,          # 学习率上升阶段占总步数的比例（10%）
        anneal_strategy='cos',  # 退火策略：余弦
        div_factor=10.0,        # 初始学习率 = eta_max / div_factor
        final_div_factor=100.0, # 最终学习率 = eta_max / final_div_factor
        three_phase=False,      # 使用两阶段策略（学习率上升+下降）
        by_epoch=False,         # 按迭代计算
        verbose=False           # 不打印详细信息
    )
]

# 训练循环配置
runner = dict(
    type='IterBasedRunner',
    max_iters=39800             # 总训练迭代次数
)

# OneCycleLR 策略优势说明：
# 1. 快速收敛：在训练初期快速上升学习率，加速收敛
# 2. 避免过拟合：学习率在后期快速下降，防止过拟合
# 3. 动量调度：自动调整动量，提高训练稳定性
# 4. 超参数少：相比其他策略，需要调整的超参数更少
# 5. 适合Transformer：特别适合SegFormer等Transformer模型

# 使用建议：
# 1. max_lr: 通常设置为初始学习率的5-10倍
# 2. pct_start: 建议0.1-0.3，控制上升阶段长度
# 3. div_factor: 建议10.0，控制初始学习率
# 4. final_div_factor: 建议100.0，控制最终学习率
# 5. 如果收敛过慢，可以适当增加max_lr
# 6. 如果出现过拟合，可以减少max_lr或增加final_div_factor

# 与其他策略的对比：
# - vs CosineAnnealingLR: 收敛更快，但可能不如余弦退火稳定
# - vs PolyLR: 通常能获得更好的最终性能
# - vs ReduceLROnPlateau: 不需要验证指标，但需要预设总步数
