## MS_CAM SegFormer 总模型说明

本文汇总当前训练运行所涉及的模型框架代码与结构，方便快速理解并绘制整体框架图。核心由 “SegFormer 编码器-解码器” 与自定义的 MS_CAM 注意力模块组成。

### 1. 组件与文件位置
- Backbone（MiT）：`mmseg/models/backbones/mix_transformer.py`
- Decode Head（集成 MS_CAM）：`mmseg/models/decode_heads/segformer_head.py`
- MS_CAM 模块实现：`MS_CAM.py`
- 训练入口与配置加载：`tools/train.py`（通过配置选择上述组件）

### 2. 关键代码（可直接参考/复用）

#### 2.1 MS_CAM 模块（`MS_CAM.py`）
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSepConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()
        self.depth = nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride,
                               padding=padding, dilation=dilation, groups=in_ch, bias=False)
        self.point = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.point(self.depth(x))))

class DynamicChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, 1, bias=True)
        self.sig = nn.Sigmoid()
    def forward(self, x):
        att = self.fc2(self.act(self.fc1(F.adaptive_avg_pool2d(x, 1))))
        return x * self.sig(att)

class MS_CAM(nn.Module):
    """多尺度上下文注意力：多尺度深度可分离卷积 + 全局分支 + 通道注意力"""
    def __init__(self, in_ch, out_ch=None, reduction=8, branch_channels=None):
        super().__init__()
        out_ch = out_ch or in_ch
        branch_channels = branch_channels or max(8, in_ch // 2)
        self.branch1 = DepthwiseSepConv(in_ch, branch_channels, 3, padding=1)
        self.branch2 = DepthwiseSepConv(in_ch, branch_channels, 5, padding=2)
        self.branch3 = DepthwiseSepConv(in_ch, branch_channels, 3, padding=2, dilation=2)
        self.global_pool_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_channels, 1, bias=False),
            nn.ReLU(inplace=True)
        )
        fused_channels = branch_channels * 4
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(fused_channels, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.dyn_att = DynamicChannelAttention(out_ch, reduction=reduction)
        self.scale = nn.Parameter(torch.ones(3))  # learnable per-branch weights

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        g = self.global_pool_proj(x).expand_as(b1)
        scales = F.softmax(self.scale, dim=0)
        fused = torch.cat([
            b1 * scales[0],
            b2 * scales[1],
            b3 * scales[2],
            g * (scales.sum() / 3.)
        ], dim=1)
        out = self.conv_fuse(fused)
        return self.dyn_att(out)
```

#### 2.2 SegFormer Decode Head 集成 MS_CAM（`mmseg/models/decode_heads/segformer_head.py`）
仅保留与 MS_CAM 相关的核心部分，展示解码器如何插入注意力模块。

```python
import os, sys
from mmseg.ops import resize
from ..builder import HEADS
from .decode_head import BaseDecodeHead

# ---- MS_CAM 导入（确保项目根目录在 sys.path）----
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from MS_CAM import MS_CAM

class AttentionModule(nn.Module):
    """包装 MS_CAM，使其可被解码头直接调用"""
    def __init__(self, dim, num_classes=2):
        super().__init__()
        self.ms_cam = MS_CAM(in_ch=dim, out_ch=dim, reduction=8, branch_channels=None)
    def forward(self, x):
        return self.ms_cam(x)

@HEADS.register_module()
class SegFormerHead(BaseDecodeHead):
    """SegFormer 解码头（精简示意）"""
    def __init__(self, feature_strides, **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)
        self.feature_strides = feature_strides
        self.embedding_dim = self.channels
        # 若 cfg.use_ms_cam=True，则启用 AttentionModule
        self.ca = AttentionModule(self.embedding_dim, self.num_classes)
        # 省略：MLP 颈部、上采样和分类卷积等标准 SegFormer 逻辑

    def forward(self, inputs):
        # 1) 将多尺度特征通过 MLP 统一到 embedding_dim 并上采样到最高分辨率
        # 2) 拼接后送入 MS_CAM 注意力增强
        x = self.ca(x)
        # 3) 分类卷积 -> logits，最后 resize 到输出尺寸
        out = self.cls_seg(x)
        return out
```

#### 2.3 Backbone（MiT 示例，`mmseg/models/backbones/mix_transformer.py`）
解码头之前的特征由 MiT 产生，SegFormer 结构保持不变，仅截取核心声明：
```python
@BACKBONES.register_module()
class MixVisionTransformer(nn.Module):
    """MiT 主干，输出多尺度特征 [C2, C3, C4, C5] 供解码头使用"""
    def __init__(self, embed_dims=[64, 128, 320, 512], num_heads=[1,2,5,8], ...):
        ...
    def forward(self, x):
        # 输出 list[tensor]: [(B,C2,H/4,W/4), ..., (B,C5,H/32,W/32)]
        return outs
```

### 3. 总体数据流
1. 输入图像 -> MiT Backbone (`MixVisionTransformer`) 提取多尺度特征。
2. SegFormer Head 将多尺度特征投影到统一通道并上采样对齐。
3. 特征进入 `AttentionModule`（内部调用 `MS_CAM`）做多尺度上下文融合与通道注意力。
4. 分类卷积生成语义分割 logits，`resize` 恢复到输入分辨率。

### 4. 绘图提示
根据上述代码，可按如下节点绘制框架图：
```
Image
  ↓
MixVisionTransformer (C2,C3,C4,C5)
  ↓ MLP/upsample/concat
SegFormer Head features (B, embed_dim, H, W)
  ↓
MS_CAM (多尺度 depthwise 分支 + GAP + 通道注意力)
  ↓
Classifier Conv
  ↓
Segmentation Logits (upsample -> input size)
```

> 说明：如需调整是否启用 MS_CAM，可在对应 SegFormer 配置中控制（例如为解码头增加开关或改用其他注意力模块）。

