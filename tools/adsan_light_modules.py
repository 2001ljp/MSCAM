"""
ADSAN-Light: 轻量级植物病害感知模块
参数量压缩版本，保持核心功能的同时大幅减少参数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule
from mmseg.models.builder import MODELS


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积，大幅减少参数量"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class LightDiseaseShapeAwareModule(nn.Module):
    """轻量级病斑形状感知模块"""
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        
        # 使用深度可分离卷积
        self.shape_conv = DepthwiseSeparableConv(in_channels, in_channels // reduction)
        self.shape_conv2 = DepthwiseSeparableConv(in_channels // reduction, in_channels // reduction)
        
        # 轻量级注意力机制
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels // reduction, in_channels // (reduction * 2)),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // (reduction * 2), in_channels // reduction),
            nn.Sigmoid()
        )
        
        # 输出投影
        self.output_conv = nn.Conv2d(in_channels // reduction, in_channels, 1)
        
    def forward(self, x):
        # 形状特征提取
        shape_feat = self.shape_conv(x)
        shape_feat = self.shape_conv2(shape_feat)
        
        # 全局注意力
        b, c, h, w = shape_feat.shape
        global_feat = self.global_pool(shape_feat).view(b, c)
        attention = self.fc(global_feat).view(b, c, 1, 1)
        
        # 应用注意力
        shape_feat = shape_feat * attention
        
        # 输出投影
        output = self.output_conv(shape_feat)
        
        return output + x


class LightAdaptiveMultiScaleModule(nn.Module):
    """轻量级自适应多尺度模块"""
    def __init__(self, in_channels, scales=[1, 2, 4]):
        super().__init__()
        self.scales = scales
        
        # 使用深度可分离卷积的多尺度分支
        self.scale_convs = nn.ModuleList()
        for scale in scales:
            if scale == 1:
                conv = DepthwiseSeparableConv(in_channels, in_channels // len(scales))
            else:
                conv = nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=scale*2+1, 
                             padding=scale, dilation=scale, groups=in_channels),
                    nn.Conv2d(in_channels, in_channels // len(scales), 1),
                    nn.BatchNorm2d(in_channels // len(scales)),
                    nn.ReLU(inplace=True)
                )
            self.scale_convs.append(conv)
        
        # 轻量级融合
        self.fusion = nn.Conv2d(in_channels, in_channels, 1)
        
    def forward(self, x):
        scale_features = []
        for conv in self.scale_convs:
            scale_features.append(conv(x))
        
        # 简单拼接融合
        multi_scale_feat = torch.cat(scale_features, dim=1)
        output = self.fusion(multi_scale_feat)
        
        return output + x


class LightBoundaryLocalizationModule(nn.Module):
    """轻量级边界定位模块"""
    def __init__(self, in_channels):
        super().__init__()
        
        # 使用深度可分离卷积
        self.edge_conv = DepthwiseSeparableConv(in_channels, in_channels // 2)
        self.edge_conv2 = DepthwiseSeparableConv(in_channels // 2, in_channels // 4)
        
        # 轻量级边界检测
        self.boundary_conv = nn.Conv2d(in_channels // 4, 1, 3, padding=1)
        
        # 输出投影
        self.output_conv = nn.Conv2d(in_channels // 4, in_channels, 1)
        
    def forward(self, x):
        # 边界特征提取
        edge_feat = self.edge_conv(x)
        edge_feat = self.edge_conv2(edge_feat)
        
        # 边界检测
        boundary = torch.sigmoid(self.boundary_conv(edge_feat))
        
        # 应用边界信息
        edge_feat = edge_feat * boundary
        
        # 输出投影
        output = self.output_conv(edge_feat)
        
        return output + x


class LightDiseaseClassificationModule(nn.Module):
    """轻量级病害分类模块"""
    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        
        # 使用深度可分离卷积
        self.class_conv = DepthwiseSeparableConv(in_channels, in_channels // 2)
        self.class_conv2 = DepthwiseSeparableConv(in_channels // 2, in_channels // 4)
        
        # 轻量级分类头
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels // 4, num_classes),
            nn.Softmax(dim=1)
        )
        
        # 输出投影
        self.output_conv = nn.Conv2d(in_channels // 4, in_channels, 1)
        
    def forward(self, x):
        # 分类特征提取
        class_feat = self.class_conv(x)
        class_feat = self.class_conv2(class_feat)
        
        # 病害分类
        disease_type = self.classifier(class_feat)
        
        # 输出投影
        output = self.output_conv(class_feat)
        
        return output + x, disease_type


class LightFeatureFusionModule(nn.Module):
    """轻量级特征融合模块"""
    def __init__(self, in_channels):
        super().__init__()
        
        # 轻量级融合策略
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, shape_feat, scale_feat, boundary_feat, class_feat):
        # 简单拼接融合
        fused_feat = torch.cat([shape_feat, scale_feat, boundary_feat, class_feat], dim=1)
        output = self.fusion_conv(fused_feat)
        
        return output


@MODELS.register_module()
class ADSANLight(BaseModule):
    """轻量级植物病害感知模块 (ADSAN-Light)"""
    
    def __init__(self, in_channels=256, num_classes=3, reduction=4):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # 轻量级核心模块
        self.shape_aware = LightDiseaseShapeAwareModule(in_channels, reduction)
        self.multi_scale = LightAdaptiveMultiScaleModule(in_channels)
        self.boundary_loc = LightBoundaryLocalizationModule(in_channels)
        self.disease_class = LightDiseaseClassificationModule(in_channels, num_classes)
        
        # 轻量级特征融合
        self.feature_fusion = LightFeatureFusionModule(in_channels)
        
        # 最终输出
        self.final_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 1)
        )
        
    def forward(self, x):
        # 核心功能模块
        shape_feat = self.shape_aware(x)
        scale_feat = self.multi_scale(x)
        boundary_feat = self.boundary_loc(x)
        class_feat, disease_type = self.disease_class(x)
        
        # 特征融合
        fused_feat = self.feature_fusion(shape_feat, scale_feat, boundary_feat, class_feat)
        
        # 最终输出
        output = self.final_conv(fused_feat)
        
        return output + x, disease_type


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 测试轻量级ADSAN模块
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = ADSANLight(in_channels=256, num_classes=3).to(device)
    
    # 计算参数量
    total_params = count_parameters(model)
    print(f"ADSAN-Light 总参数量: {total_params:,}")
    
    # 测试前向传播
    x = torch.randn(1, 256, 64, 64).to(device)
    
    import time
    start_time = time.time()
    output, disease_type = model(x)
    end_time = time.time()
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"病害类型形状: {disease_type.shape}")
    print(f"推理时间: {(end_time - start_time) * 1000:.2f} ms")
    print(f"FPS: {1000 / ((end_time - start_time) * 1000):.2f}")
