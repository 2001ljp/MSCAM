# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------
import numpy as np
import torch.nn as nn
import torch
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from collections import OrderedDict
import math
from mmseg.ops import resize
from ..builder import HEADS
from .decode_head import BaseDecodeHead
from mmseg.models.utils import *
import attr
from mmseg.models.backbones.attention import *
from IPython import embed

import torch.nn as nn

import torch

# =============================================================================
# 原有AttentionModule（MSCA）代码 - 已替换为ADSAN，保留作为备份
# =============================================================================
# class AttentionModule(nn.Module):
#     def __init__(self, dim):
#         super().__init__()
#         # 使用5x5核的卷积层，应用深度卷积
#         self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
# 
#         # 两组卷积层，分别使用1x7和7x1核，用于跨度不同的特征提取，均应用深度卷积
#         self.conv0_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
#         self.conv0_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
# 
#         # 另外两组卷积层，使用更大的核进行特征提取，分别为1x11和11x1，也是深度卷积
#         self.conv1_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
#         self.conv1_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)
# 
#         # 使用中等尺寸的核进行特征提取，为1x15和15x1，深度卷积（优化后的大小）
#         self.conv2_1 = nn.Conv2d(dim, dim, (1, 15), padding=(0, 7), groups=dim)
#         self.conv2_2 = nn.Conv2d(dim, dim, (15, 1), padding=(7, 0), groups=dim)
# 
#         # 最后一个1x1卷积层，用于整合上述所有特征提取的结果
#         self.conv3 = nn.Conv2d(dim, dim, 1)
#         
#         # 添加BatchNorm和激活函数
#         self.bn = nn.BatchNorm2d(dim)
#         self.act = nn.ReLU(inplace=True)
#         
#         # 添加通道注意力机制
#         self.channel_attention = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(dim, max(dim//16, 4), 1),  # 确保最小通道数
#             nn.ReLU(inplace=True),
#             nn.Conv2d(max(dim//16, 4), dim, 1),
#             nn.Sigmoid()
#         )
# 
#     def forward(self, x):
#         u = x.clone() # 克隆输入x，以便之后与注意力加权的特征进行相乘
#         attn = self.conv0(x) # 应用初始的5x5卷积
# 
#         # 应用1x7和7x1卷积，进一步提取特征
#         attn_0 = self.conv0_1(attn)
#         attn_0 = self.conv0_2(attn_0)
# 
#         # 应用1x11和11x1卷积，进一步提取特征
#         attn_1 = self.conv1_1(attn)
#         attn_1 = self.conv1_2(attn_1)
# 
#         # 应用1x15和15x1卷积，进一步提取特征
#         attn_2 = self.conv2_1(attn)
#         attn_2 = self.conv2_2(attn_2)
#         
#         # 将所有特征提取的结果相加
#         attn = attn + attn_0 + attn_1 + attn_2
# 
#         # 应用最后的1x1卷积层整合特征，并添加BN和激活
#         attn = self.act(self.bn(self.conv3(attn)))
#         
#         # 应用通道注意力
#         channel_weight = self.channel_attention(attn)
#         attn = attn * channel_weight
# 
#         return attn * u # 将原始输入和注意力加权的特征相乘，返回最终结果

# =============================================================================
# BEMSSANet (Boundary Enhanced Multi-Scale Shape-Aware Network) 模块
# 边界增强多尺度形状感知网络，专门针对植物病害分割任务设计
# 替换原有的ADSAN模块
# =============================================================================

# 导入MS_CAM模块（替换原有的BEMSSANet模块）
import sys
import os

# 原ADSAN导入（已注释保留）
# from tools.adsan_modules import ADSAN
# from correct_lightweight_disease_net import BEMSSANet

# 导入MS_CAM模块 - 如果导入失败则直接报错停止训练
try:
    # 尝试从项目根目录导入MS_CAM模块
    current_dir = os.path.dirname(__file__)
    project_root = os.path.join(current_dir, '../../..')
    project_root = os.path.abspath(project_root)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    from MS_CAM import MS_CAM
except ImportError as e:
    error_msg = f"""
❌ MS_CAM模块导入失败！训练终止。

错误详情: {e}

请检查以下问题：
1. MS_CAM.py文件是否存在且内容完整
2. MS_CAM.py文件是否在项目根目录下
3. MS_CAM.py文件中是否正确定义了MS_CAM类
4. 当前工作目录是否正确

项目根目录: {project_root}
当前文件位置: {__file__}

修复建议：
- 确保MS_CAM.py文件存在且不为空
- 检查MS_CAM.py文件中的类定义是否正确
- 重新运行训练脚本
"""
    print(error_msg)
    raise ImportError(error_msg)

class AttentionModule(nn.Module):
    """
    MS_CAM注意力模块 - 多尺度上下文注意力模块
    专门针对植物病害分割任务优化的轻量级特征增强模块
    使用深度可分离卷积和多尺度特征融合
    """
    def __init__(self, dim, num_classes=2):
        super().__init__()
        self.dim = dim
        
        # 使用MS_CAM模块作为核心注意力机制
        self.ms_cam = MS_CAM(
            in_ch=dim, 
            out_ch=dim,  # 保持输入输出通道数一致
            reduction=8,  # 通道注意力降维比例
            branch_channels=None  # 使用默认的分支通道数
        )
        
    def forward(self, x):
        # 直接使用MS_CAM模块进行特征增强
        output = self.ms_cam(x)
        return output

class TAPI():
    def __init__(self, decay, dynamic_weight=True, n=20):
        self.decay = decay
        self.dynamic_weight = dynamic_weight
        self.prev_params = None
        self.n = n
        self.param_history = None
        self.history_index = 0
        
    def compute_dynamic_weight(self, old, new):
        if self.prev_params is not None:
            # 计算参数的变化率
            change = new - self.prev_params
            # 使用变化率的绝对值作为权重，也可以考虑其他形式的调整
            weight = torch.abs(change)
            # 对权重进行归一化
            weight /= weight.sum()
            return weight
        else:
            # 第一次调用时，返回均匀权重
            return torch.ones_like(new) / len(new)

    def update_average(self, old, new):
        return old * self.decay + (1 - self.decay) * new

    def update_model_average(self, ema_model, current_model):
        if self.param_history is None:
            # 初始化参数历史记录
            self.param_history = [[torch.zeros_like(p.data) for _ in range(self.n)]
                                  for p in current_model.parameters()]

        for i, (current_params, ema_params) in enumerate(zip(current_model.parameters(), ema_model.parameters())):
            # 更新参数历史记录
            self.param_history[i].pop(0)
            self.param_history[i].append(current_params.data.clone())

            # 计算加权平均
            weights = torch.linspace(1, self.n, steps=self.n)
            weights /= weights.sum()  # 对权重进行归一化
            weighted_avg_param = sum([w * p for w, p in zip(weights, self.param_history[i])])

            # 使用加权平均值更新EMA参数
            ema_params.data = self.update_average(ema_params.data, weighted_avg_param) 
            
class SparseLinear(nn.Module):
    def __init__(self, input_dim, output_dim, sparsity):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.sparsity = sparsity

        # Create a dense weight matrix
        self.weight = nn.Parameter(torch.Tensor(output_dim, input_dim))
        self.bias = nn.Parameter(torch.Tensor(output_dim))

        # Initialize weights and biases
        self.reset_parameters()

        # Apply sparsity
        self.apply_sparsity()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def apply_sparsity(self):
        with torch.no_grad():
            mask = (torch.rand(self.weight.size()) > self.sparsity).float()
            self.weight *= mask

    def forward(self, input):
        return F.linear(input, self.weight, self.bias)

class SGUP(nn.Module):
    """
    SGUP with Sparse Linear Layers
    """
    def __init__(self, input_dim=2048, embed_dim=768, sparsity=0.5,ema_decay=0.99):
        super().__init__()
        self.proj = SparseLinear(input_dim, embed_dim, sparsity)
        self.ema = TAPI(decay=ema_decay)
    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        self.ema.update_model_average(self, self)
        
        return x

@HEADS.register_module()
class SegFormerHead(BaseDecodeHead):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """
    def __init__(self, feature_strides, **kwargs):
        super(SegFormerHead, self).__init__(input_transform='multiple_select', **kwargs)
        assert len(feature_strides) == len(self.in_channels)
        assert min(feature_strides) == feature_strides[0]
        self.feature_strides = feature_strides

        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = self.in_channels

        decoder_params = kwargs['decoder_params']
        embedding_dim = decoder_params['embed_dim']

        self.linear_c4 = SGUP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = SGUP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = SGUP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = SGUP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_fuse = ConvModule(
            in_channels=embedding_dim*4,
            out_channels=embedding_dim,
            kernel_size=1,
            norm_cfg=dict(type='BN', requires_grad=True)
        )
        
        # 使用MS_CAM注意力模块替换原有的BEMSSANet（如果效果不好可以恢复原来的模块）
        # 原代码：self.ca = SFAM(embedding_dim,embedding_dim)
        # 原代码：self.ca = AttentionModule(embedding_dim)  # 旧的MSCA模块
        # 原代码：self.ca = AttentionModule(embedding_dim, self.num_classes)  # 旧的ADSAN模块
        # 原代码：self.ca = AttentionModule(embedding_dim, self.num_classes)  # 旧的BEMSSANet模块
        self.ca = AttentionModule(embedding_dim, self.num_classes)  # 新的MS_CAM模块
        self.linear_pred = nn.Conv2d(embedding_dim, self.num_classes, kernel_size=1)

    def forward(self, inputs):
        x = self._transform_inputs(inputs)  # len=4, 1/4,1/8,1/16,1/32
        c1, c2, c3, c4 = x

        ############## MLP decoder on C1-C4 ###########
        n, _, h, w = c4.shape

        _c4 = self.linear_c4(c4).permute(0,2,1).reshape(n, -1, c4.shape[2], c4.shape[3])
        _c4 = resize(_c4, size=c1.size()[2:],mode='bilinear',align_corners=False)

        _c3 = self.linear_c3(c3).permute(0,2,1).reshape(n, -1, c3.shape[2], c3.shape[3])
        _c3 = resize(_c3, size=c1.size()[2:],mode='bilinear',align_corners=False)

        _c2 = self.linear_c2(c2).permute(0,2,1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c2 = resize(_c2, size=c1.size()[2:],mode='bilinear',align_corners=False)

        _c1 = self.linear_c1(c1).permute(0,2,1).reshape(n, -1, c1.shape[2], c1.shape[3])

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))

        x = self.dropout(_c)
        x = self.ca(x)  # 使用MS_CAM注意力模块（替换原有的BEMSSANet）
        x = self.linear_pred(x)

        return x
