# 损失函数使用说明

## 概述

本项目实现了多种适用于图像分割任务的损失函数，特别针对水稻病害分割任务进行了优化。

## 可用的损失函数

### 1. Unified Focal Loss (推荐)

**特点**：
- 结合Dice损失和Focal交叉熵损失
- 处理类别不平衡问题
- 适合分割任务

**参数**：
- `alpha`: Dice损失权重 (默认0.5)
- `gamma`: Focal参数 (默认2.0)
- `delta`: 平衡参数 (默认0.5)
- `ignore_index`: 忽略的标签值 (默认255)

**使用方法**：
```python
# 在配置文件中
loss_decode = dict(
    type='UnifiedFocalLoss',
    alpha=0.6,      # Dice损失权重
    gamma=2.0,      # Focal参数
    delta=0.5,      # 平衡参数
    ignore_index=255,
    loss_weight=1.0
)
```

### 2. SPix-WCE Loss

**特点**：
- 基于超像素的加权交叉熵损失
- 利用超像素先验
- 适合农业图像分割

**参数**：
- `num_classes`: 类别数量
- `sp_weight`: 超像素一致性权重
- `class_weights`: 类别权重

**使用方法**：
```python
loss_decode = dict(
    type='SPixWCELoss',
    num_classes=2,
    sp_weight=0.3,
    class_weights=[0.1, 0.9],  # 背景:病斑权重
    loss_weight=1.0
)
```

### 3. Boundary Loss

**特点**：
- 关注分割边界的质量
- 适用于精细分割任务

**参数**：
- `boundary_weight`: 边界损失权重
- `kernel_size`: 边界检测核大小

**使用方法**：
```python
loss_decode = dict(
    type='BoundaryLoss',
    boundary_weight=1.0,
    kernel_size=3,
    loss_weight=1.0
)
```

## 组合使用

可以组合多个损失函数：

```python
loss_decode = [
    dict(type='UnifiedFocalLoss', alpha=0.6, gamma=2.0, loss_weight=0.7),
    dict(type='BoundaryLoss', boundary_weight=1.0, loss_weight=0.3)
]
```

## 针对水稻病害分割的推荐配置

### 基础配置（推荐开始使用）
```python
loss_decode = dict(
    type='UnifiedFocalLoss',
    alpha=0.6,      # 稍微偏向Dice损失
    gamma=2.0,      # 标准Focal参数
    delta=0.5,      # 平衡参数
    loss_weight=1.0
)
```

### 高级配置（如果基础配置效果不够好）
```python
loss_decode = [
    dict(type='UnifiedFocalLoss', alpha=0.6, gamma=2.0, loss_weight=0.7),
    dict(type='BoundaryLoss', boundary_weight=1.0, loss_weight=0.3)
]
```

### 处理严重类别不平衡
```python
loss_decode = dict(
    type='SPixWCELoss',
    num_classes=2,
    sp_weight=0.3,
    class_weights=[0.1, 0.9],  # 给病斑类更高权重
    loss_weight=1.0
)
```

## 测试损失函数

运行测试脚本验证损失函数是否正常工作：

```bash
python simple_test_loss.py
```

## 注意事项

1. **参数调优**：
   - `alpha`: 控制Dice损失和Focal损失的平衡
   - `gamma`: 控制难易样本的权重
   - `class_weights`: 处理类别不平衡

2. **性能影响**：
   - Unified Focal Loss: 计算开销适中
   - SPix-WCE Loss: 需要超像素信息
   - Boundary Loss: 额外的边界计算

3. **兼容性**：
   - 所有损失函数都兼容现有的训练流程
   - 支持梯度反向传播
   - 支持多GPU训练

## 故障排除

如果遇到问题：

1. **维度错误**：确保输入格式为 `[N, C, H, W]` 和 `[N, H, W]`
2. **注册错误**：检查MODELS注册表是否正确导入
3. **梯度错误**：确保输入张量需要梯度

## 更新日志

- v1.0: 实现Unified Focal Loss
- v1.1: 添加SPix-WCE Loss和Boundary Loss
- v1.2: 修复维度处理问题
- v1.3: 添加测试脚本和使用说明
