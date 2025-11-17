# MMCV 兼容性问题修复说明

## 问题分析

### 错误信息
```
ModuleNotFoundError: No module named 'mmcv.runner'
```

### 根本原因

1. **MMCV 版本升级导致的模块迁移**
   - 你使用的是 **MMCV 2.0.0**（从日志中可以看到）
   - 在 MMCV 2.0+ 版本中，`mmcv.runner` 模块已被移除
   - 相关功能已迁移到 `mmengine` 包中

2. **代码库中的混用问题**
   - 部分文件已正确使用 `mmengine`（如 `models/backbones/mix_transformer.py`）
   - 但 `apis/inference.py` 和 `apis/test.py` 仍在使用旧的 `mmcv.runner`
   - 这导致训练时正常（因为训练代码使用 mmengine），但推理时失败

3. **为什么训练成功但推理失败**
   - 训练过程使用的是 MMEngine 的新训练框架（通过配置文件）
   - 推理时调用 `mmseg.apis.inference`，该模块仍使用旧的 `mmcv.runner`
   - 因此训练完成，但自动推理阶段报错

## 修复方案

### 已修复的文件

#### 1. `mmseg/apis/inference.py`
**问题**：使用 `from mmcv.runner import load_checkpoint`

**修复**：添加兼容性导入
```python
# 兼容性修复：MMCV 2.0+ 使用 mmengine.runner
try:
    from mmengine.runner import load_checkpoint
except ImportError:
    from mmcv.runner import load_checkpoint
```

#### 2. `mmseg/apis/test.py`
**问题**：使用 `from mmcv.runner import get_dist_info`

**修复**：添加兼容性导入
```python
# 兼容性修复：MMCV 2.0+ 使用 mmengine.dist
try:
    from mmengine.dist import get_dist_info
except ImportError:
    from mmcv.runner import get_dist_info
```

### 模块迁移对照表

| 旧模块 (MMCV 1.x) | 新模块 (MMCV 2.0+) |
|------------------|-------------------|
| `mmcv.runner.load_checkpoint` | `mmengine.runner.load_checkpoint` |
| `mmcv.runner.get_dist_info` | `mmengine.dist.get_dist_info` |
| `mmcv.runner.build_optimizer` | 已废弃，使用配置系统 |
| `mmcv.runner.build_runner` | 已废弃，使用配置系统 |

## 验证修复

修复后，重新运行推理应该可以正常工作：

```python
from mmseg.apis import init_segmentor, inference_segmentor
# 现在应该可以正常导入了
```

## 注意事项

1. **`apis/train.py` 未修复**
   - 该文件仍使用 `build_optimizer` 和 `build_runner`
   - 但这些是旧 API，在 MMCV 2.0+ 中已废弃
   - 如果使用新的训练框架（通过配置文件），这个文件不会被调用
   - 如果确实需要，需要重写为使用 MMEngine 的新 API

2. **其他可能的兼容性问题**
   - 如果遇到其他 `mmcv.runner` 相关的错误，按照相同模式修复
   - 优先尝试从 `mmengine` 导入，失败则回退到 `mmcv`

3. **建议**
   - 统一使用 `mmengine` 的新 API
   - 逐步移除对旧 `mmcv.runner` 的依赖
   - 保持代码库的一致性

## 修复日期
2025-01-XX

## 相关文件
- `mmseg/apis/inference.py` - 已修复
- `mmseg/apis/test.py` - 已修复
- `mmseg/apis/train.py` - 未修复（旧 API，可能不使用）

