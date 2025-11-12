# 训练效果可视化工具使用说明

## 📊 概述

本工具包提供了多种训练效果可视化方案，帮助您全面分析模型训练过程和性能表现。

## 🛠️ 工具列表

### 1. 快速可视化 (`quick_visualize.py`)
**用途**: 快速生成基础训练图表
**特点**: 
- 简单易用，一键生成
- 包含4个子图的综合分析
- 适合日常训练监控

**使用方法**:
```bash
python tools/quick_visualize.py [日志文件路径] [输出目录]
```

**生成图表**:
- 验证指标对比 (aAcc, mAcc, mIoU)
- 训练损失变化
- mIoU详细分析
- 性能总结

### 2. 论文级可视化 (`paper_visualize.py`)
**用途**: 生成适合论文发表的高质量图表
**特点**:
- 专业级图表样式
- 高分辨率输出 (300 DPI)
- 包含统计分析和表格

**使用方法**:
```bash
python tools/paper_visualize.py [日志文件路径] [输出目录]
```

**生成图表**:
- **Figure 1**: 训练指标综合分析
  - (a) 验证指标对比
  - (b) mIoU详细分析
  - (c) 训练损失变化
  - (d) 学习率调度
- **Figure 2**: 性能分析
  - (a) 性能分布直方图
  - (b) 训练稳定性分析
- **Table 1**: 性能总结表

### 3. 综合可视化 (`visualize_training_results.py`)
**用途**: 生成最全面的训练分析图表
**特点**:
- 8个不同维度的分析图表
- 包含雷达图、热力图等高级可视化
- 适合深度分析

**使用方法**:
```bash
python tools/visualize_training_results.py --log-file [日志文件] --work-dir [工作目录]
```

## 📈 图表类型说明

### 核心指标图表
1. **验证指标对比图**
   - 像素准确率 (aAcc)
   - 平均准确率 (mAcc)  
   - 平均IoU (mIoU)

2. **训练损失曲线**
   - 显示训练过程中的损失变化
   - 帮助判断收敛情况

3. **mIoU详细分析**
   - 主要性能指标趋势
   - 最佳性能点标记
   - 移动平均线

### 高级分析图表
4. **学习率调度图**
   - 显示学习率变化策略
   - 帮助分析训练策略效果

5. **性能分布直方图**
   - 显示mIoU值的分布情况
   - 包含均值和标准差信息

6. **训练稳定性分析**
   - 滚动标准差分析
   - 评估训练稳定性

7. **性能雷达图**
   - 多维度性能展示
   - 包含改进幅度和稳定性指标

8. **训练进度热力图**
   - 直观显示训练进度
   - 颜色映射性能变化

## 🎯 推荐使用场景

### 日常训练监控
```bash
# 快速查看训练效果
python tools/quick_visualize.py
```

### 论文写作
```bash
# 生成论文级图表
python tools/paper_visualize.py
```

### 深度分析
```bash
# 全面分析训练过程
python tools/visualize_training_results.py --log-file your_log.log
```

## 📁 输出文件说明

### 快速可视化输出
```
plots/
├── training_analysis.png    # 4合1综合分析图
```

### 论文级可视化输出
```
paper_plots/
├── figure1_training_metrics.png      # 图1: 训练指标分析
├── figure2_performance_analysis.png  # 图2: 性能分析
└── table1_performance_summary.png    # 表1: 性能总结
```

### 综合可视化输出
```
work_dirs/your_model/
├── training_analysis_comprehensive.png  # 8合1综合分析图
└── individual_plots/                    # 单独图表文件夹
    ├── training_loss.png
    └── validation_metrics.png
```

## 🔧 自定义配置

### 修改图表样式
在脚本中修改 `plt.rcParams` 设置：
```python
plt.rcParams.update({
    'font.size': 12,           # 字体大小
    'figure.dpi': 300,         # 分辨率
    'savefig.dpi': 300,        # 保存分辨率
    'font.family': 'serif',    # 字体族
})
```

### 修改颜色方案
```python
# 自定义颜色
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
plt.plot(x, y, color=colors[0])
```

## 📊 性能指标说明

### 主要指标
- **mIoU (Mean Intersection over Union)**: 平均交并比，分割任务的核心指标
- **aAcc (Pixel Accuracy)**: 像素准确率，所有像素分类正确的比例
- **mAcc (Mean Accuracy)**: 平均准确率，各类别准确率的平均值

### 分析指标
- **最佳性能**: 训练过程中的最高指标值
- **最终性能**: 训练结束时的指标值
- **改进幅度**: 相对于初始性能的提升百分比
- **训练稳定性**: 通过标准差评估训练稳定性

## 🚀 最佳实践

1. **训练初期**: 使用快速可视化监控基本指标
2. **训练中期**: 使用论文级可视化分析趋势
3. **训练完成**: 使用综合可视化进行深度分析
4. **论文写作**: 优先使用论文级可视化输出

## ❓ 常见问题

### Q: 日志文件编码错误怎么办？
A: 脚本会自动尝试多种编码方式 (utf-8, gbk, gb2312, latin-1)

### Q: 如何修改图表标题和标签？
A: 在脚本中修改相应的 `set_title()` 和 `set_xlabel()` 函数

### Q: 图表分辨率不够高怎么办？
A: 修改 `dpi` 参数，推荐使用 300 DPI 用于论文发表

### Q: 如何添加新的指标？
A: 在 `parse_training_log()` 函数中添加新的正则表达式模式

## 📝 更新日志

- **v1.0**: 基础可视化功能
- **v1.1**: 添加论文级可视化
- **v1.2**: 增加综合分析和稳定性评估
- **v1.3**: 优化编码兼容性和错误处理
