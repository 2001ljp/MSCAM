# 分割结果生成和可视化工具使用说明

## 📊 概述

本工具包提供了完整的训练后分割结果生成和可视化功能，包括自动推理、结果对比、性能分析等。

## 🛠️ 工具列表

### 1. 自动推理集成 (`train.py`)
**功能**: 训练完成后自动生成分割结果图像
**特点**: 
- 训练完成后自动触发
- 使用最佳模型权重进行推理
- 生成验证集样本的分割结果
- 自动生成推理报告

### 2. 推理和可视化脚本 (`inference_and_visualize.py`)
**功能**: 独立的分割推理和可视化工具
**特点**:
- 支持单张图像推理
- 支持批量数据集推理
- 生成多种类型的对比图
- 自动计算性能指标

**使用方法**:
```bash
# 单张图像推理
python tools/inference_and_visualize.py config.py checkpoint.pth --single-image image.jpg

# 批量推理
python tools/inference_and_visualize.py config.py checkpoint.pth --dataset config.py --num-samples 10
```

### 3. 高级可视化工具 (`advanced_visualization.py`)
**功能**: 提供丰富的分割结果可视化功能
**特点**:
- 综合对比图（原图、真值、预测、错误分析）
- 性能指标可视化
- 混淆矩阵热力图
- 批量结果总结分析

### 4. 测试脚本 (`test_inference.py`)
**功能**: 验证推理管道是否正常工作
**使用方法**:
```bash
python tools/test_inference.py
```

## 📈 生成的可视化内容

### 基础对比图
1. **原图、真值、预测对比**
   - 原始图像
   - 真值分割掩码
   - 预测分割结果
   - 叠加显示效果

### 高级分析图
2. **错误分析图**
   - 绿色：正确预测
   - 红色：假阳性（误报）
   - 蓝色：假阴性（漏报）

3. **性能指标显示**
   - IoU (Intersection over Union)
   - Precision (精确率)
   - Recall (召回率)
   - F1-Score
   - Accuracy (准确率)
   - 混淆矩阵统计

4. **类别分布分析**
   - 真值与预测的类别分布对比
   - 像素数量统计

5. **批量结果总结**
   - 指标分布箱线图
   - IoU变化趋势
   - 指标相关性热力图
   - 统计摘要

## 🎯 使用场景

### 训练完成后自动生成
```bash
# 正常训练，完成后自动生成分割结果
python tools/train.py config.py
```

### 手动推理单张图像
```bash
# 对单张图像进行推理
python tools/inference_and_visualize.py config.py checkpoint.pth --single-image test.jpg
```

### 批量验证集推理
```bash
# 对验证集进行批量推理
python tools/inference_and_visualize.py config.py checkpoint.pth --dataset config.py --num-samples 20
```

### 使用已有权重推理
```bash
# 使用训练好的权重进行推理
python tools/inference_and_visualize.py configs/segformer.py work_dirs/best_model.pth --dataset configs/segformer.py
```

## 📁 输出文件结构

### 训练完成后自动生成
```
work_dirs/your_model/
├── inference_results/                    # 推理结果目录
│   ├── comparison_000.png               # 基础对比图
│   ├── comparison_001.png
│   ├── advanced_comparison_000.png      # 高级对比图
│   ├── advanced_comparison_001.png
│   ├── inference_report.json            # 推理报告
│   ├── inference_report.png             # 可视化报告
│   └── batch_summary_advanced.png       # 批量总结图
```

### 手动推理输出
```
inference_results/
├── seg_test_image.png                   # 分割结果
├── vis_test_image.png                   # 可视化结果
├── comparison_000.png                   # 对比图
├── advanced_comparison_000.png          # 高级对比图
├── inference_report.json                # 性能报告
└── batch_summary_advanced.png           # 总结图
```

## 📊 性能指标说明

### 主要指标
- **IoU (Intersection over Union)**: 交并比，分割任务的核心指标
- **Precision**: 精确率，预测为前景的像素中真正为前景的比例
- **Recall**: 召回率，真正为前景的像素中被正确预测的比例
- **F1-Score**: 精确率和召回率的调和平均
- **Accuracy**: 整体准确率，所有像素分类正确的比例

### 混淆矩阵
- **TP (True Positive)**: 真正例，正确预测为前景
- **TN (True Negative)**: 真负例，正确预测为背景
- **FP (False Positive)**: 假正例，错误预测为前景
- **FN (False Negative)**: 假负例，错误预测为背景

## 🔧 自定义配置

### 修改类别名称和颜色
在 `inference_and_visualize.py` 中修改：
```python
# 初始化高级可视化器
self.advanced_visualizer = AdvancedSegmentationVisualizer(
    class_names=['背景', '病害区域'],  # 修改类别名称
    palette=[[0, 0, 0], [255, 0, 0]]  # 修改颜色调色板
)
```

### 调整推理样本数量
在 `train.py` 中修改：
```python
# 进行推理
results = inferencer.inference_dataset(
    dataset_cfg=val_dataset_cfg,
    num_samples=10,  # 修改推理样本数量
    save_comparison=True
)
```

### 修改输出分辨率
在可视化函数中修改：
```python
# 调整图像大小
target_size = (512, 512)  # 修改目标尺寸
```

## 🚀 最佳实践

1. **训练监控**: 使用自动推理功能监控训练效果
2. **结果分析**: 重点关注IoU和错误分析图
3. **批量验证**: 定期对验证集进行批量推理
4. **性能优化**: 根据错误分析图调整模型或数据

## ❓ 常见问题

### Q: 推理过程中出现内存不足怎么办？
A: 减少 `num_samples` 参数，或者降低图像分辨率

### Q: 如何修改调色板颜色？
A: 在 `AdvancedSegmentationVisualizer` 初始化时修改 `palette` 参数

### Q: 推理速度很慢怎么办？
A: 确保使用GPU进行推理，检查 `device` 参数设置

### Q: 如何添加新的性能指标？
A: 在 `calculate_metrics` 函数中添加新的指标计算

### Q: 生成的图像质量不够高怎么办？
A: 修改 `dpi` 参数，推荐使用 300 DPI

## 📝 更新日志

- **v1.0**: 基础推理和可视化功能
- **v1.1**: 添加高级可视化分析
- **v1.2**: 集成训练后自动推理
- **v1.3**: 优化错误处理和兼容性
- **v1.4**: 添加批量结果总结功能

## 🎉 使用示例

### 完整工作流程
```bash
# 1. 开始训练（会自动生成分割结果）
python tools/train.py configs/segformer.py

# 2. 训练完成后查看结果
ls work_dirs/segformer/inference_results/

# 3. 手动推理更多样本
python tools/inference_and_visualize.py configs/segformer.py work_dirs/segformer/best_model.pth --dataset configs/segformer.py --num-samples 50

# 4. 查看生成的报告和图像
open work_dirs/segformer/inference_results/inference_report.json
```

现在您可以在训练完成后自动获得丰富的分割结果可视化，帮助您更好地分析和评估模型性能！
