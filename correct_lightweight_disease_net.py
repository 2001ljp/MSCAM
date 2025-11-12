"""
植物病害分割网络 - 边界增强多尺度形状感知网络
Plant Disease Segmentation Network - Boundary Enhanced Multi-Scale Shape-Aware Network (BEMSSA)

目标：参数量控制在30万以下
专门解决植物病害分割的3个核心问题：
1. 边界模糊 - 边界增强模块
2. 多尺度病斑 - 多尺度检测模块  
3. 形状多样性 - 形状感知模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class BEMSSANet(nn.Module):
    """
    边界增强多尺度形状感知网络 (BEMSSA)
    Boundary Enhanced Multi-Scale Shape-Aware Network
    
    设计理念：
    - 参数量严格控制在30万以下
    - 专门针对植物病害分割的3个核心问题
    - 使用最轻量级的模块组合
    """
    
    def __init__(self, input_channels=3, num_classes=2):
        super().__init__()
        self.num_classes = num_classes
        
        # 1. 超轻量级特征提取器
        self.feature_extractor = UltraLightBackbone(input_channels)
        
        # 2. 边界增强模块 (Boundary Enhancement Module)
        self.boundary_enhancer = BoundaryEnhancementModule(64)
        
        # 3. 多尺度检测模块 (Multi-Scale Detection Module)
        self.multiscale_detector = MultiScaleDetectionModule(64)
        
        # 4. 形状感知模块 (Shape Awareness Module)
        self.shape_awareness = ShapeAwarenessModule(64)
        
        # 5. 轻量级特征融合
        self.feature_fusion = LightweightFusion(64, num_classes)
        
        self._initialize_weights()
    
    def forward(self, x):
        # 特征提取
        features = self.feature_extractor(x)
        
        # 边界增强
        boundary_enhanced = self.boundary_enhancer(features)
        
        # 多尺度检测
        multiscale_features = self.multiscale_detector(features)
        
        # 形状感知
        shape_features = self.shape_awareness(features)
        
        # 特征融合和分割
        segmentation = self.feature_fusion(boundary_enhanced, multiscale_features, shape_features)
        
        # 上采样到原始输入尺寸
        if segmentation.shape[2:] != x.shape[2:]:
            segmentation = F.interpolate(
                segmentation, 
                size=x.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        return segmentation
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)


class UltraLightBackbone(nn.Module):
    """超轻量级特征提取骨干网络"""
    
    def __init__(self, input_channels):
        super().__init__()
        
        # 第一层：快速下采样
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 16, 3, 2, 1),  # 1/2
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        
        # 第二层：特征提取
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 2, 1),  # 1/4
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 第三层：高级特征
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1),  # 1/8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # 轻量级残差块
        self.residual1 = LightweightResBlock(64)
        self.residual2 = LightweightResBlock(64)
    
    def forward(self, x):
        x1 = self.conv1(x)      # 1/2
        x2 = self.conv2(x1)     # 1/4
        x3 = self.conv3(x2)     # 1/8
        
        # 残差连接
        x3 = self.residual1(x3)
        x3 = self.residual2(x3)
        
        return x3


class LightweightResBlock(nn.Module):
    """轻量级残差块"""
    
    def __init__(self, channels):
        super().__init__()
        
        # 使用深度可分离卷积大幅减少参数量
        self.depthwise = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.pointwise1 = nn.Conv2d(channels, channels // 2, 1)
        self.pointwise2 = nn.Conv2d(channels // 2, channels, 1)
        
        self.bn1 = nn.BatchNorm2d(channels // 2)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        
        out = self.depthwise(x)
        out = self.pointwise1(out)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.pointwise2(out)
        out = self.bn2(out)
        
        out += residual
        out = self.relu(out)
        
        return out


class BoundaryEnhancementModule(nn.Module):
    """
    边界增强模块 (Boundary Enhancement Module)
    解决植物病害边界模糊的问题
    """
    
    def __init__(self, channels):
        super().__init__()
        
        # 边界检测卷积
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, 1, 1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True)
        )
        
        # 边界注意力
        self.boundary_attention = nn.Sequential(
            nn.Conv2d(channels // 4, 1, 7, 1, 3),
            nn.Sigmoid()
        )
        
        # 特征融合
        self.fusion = nn.Conv2d(channels + channels // 4, channels, 1)
    
    def forward(self, x):
        # 边界检测
        boundary = self.boundary_conv(x)
        
        # 边界注意力
        attention = self.boundary_attention(boundary)
        enhanced_boundary = boundary * attention
        
        # 特征融合
        combined = torch.cat([x, enhanced_boundary], dim=1)
        output = self.fusion(combined)
        
        return output


class MultiScaleDetectionModule(nn.Module):
    """
    多尺度检测模块 (Multi-Scale Detection Module)
    解决不同大小病斑的检测问题
    """
    
    def __init__(self, channels):
        super().__init__()
        
        # 多尺度卷积
        self.scale1 = nn.Conv2d(channels, channels // 4, 1, 1, 0)  # 1x1
        self.scale2 = nn.Conv2d(channels, channels // 4, 3, 1, 1)  # 3x3
        self.scale3 = nn.Conv2d(channels, channels // 4, 5, 1, 2)  # 5x5
        
        # 特征融合 - 修复通道数问题 (3个scale各输出channels//4，拼接后是3*channels//4)
        self.fusion = nn.Conv2d(3 * channels // 4, channels, 1)
    
    def forward(self, x):
        # 多尺度特征提取
        s1 = self.scale1(x)
        s2 = self.scale2(x)
        s3 = self.scale3(x)
        
        # 特征拼接
        multiscale = torch.cat([s1, s2, s3], dim=1)
        
        # 特征融合
        output = self.fusion(multiscale)
        
        return output


class ShapeAwarenessModule(nn.Module):
    """
    形状感知模块 (Shape Awareness Module)
    解决不同病害形状的识别问题
    """
    
    def __init__(self, channels):
        super().__init__()
        
        # 形状特征提取
        self.shape_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, 1, 1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True)
        )
        
        # 形状注意力
        self.shape_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels // 2, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels // 2, 1),
            nn.Sigmoid()
        )
        
        # 特征融合
        self.fusion = nn.Conv2d(channels + channels // 2, channels, 1)
    
    def forward(self, x):
        # 形状特征提取
        shape_features = self.shape_conv(x)
        
        # 形状注意力
        attention = self.shape_attention(shape_features)
        attended_shape = shape_features * attention
        
        # 特征融合
        combined = torch.cat([x, attended_shape], dim=1)
        output = self.fusion(combined)
        
        return output


class LightweightFusion(nn.Module):
    """轻量级特征融合模块"""
    
    def __init__(self, channels, num_classes):
        super().__init__()
        
        # 特征融合网络
        self.fusion_net = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        
        # 最终分割头
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, 1, 1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, num_classes, 1)
        )
    
    def forward(self, boundary_features, multiscale_features, shape_features):
        # 特征拼接
        combined = torch.cat([boundary_features, multiscale_features, shape_features], dim=1)
        
        # 特征融合
        fused = self.fusion_net(combined)
        
        # 分割预测
        segmentation = self.segmentation_head(fused)
        
        return segmentation


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = BEMSSANet(
        input_channels=3,
        num_classes=2
    )
    
    # 计算参数量
    total_params = count_parameters(model)
    print(f"模型总参数量: {total_params:,}")
    print(f"参数量是否在30万以下: {'是' if total_params < 300000 else '否'}")
    
    # 测试前向传播
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        output = model(x)
        print(f"输入形状: {x.shape}")
        print(f"输出形状: {output.shape}")
    
    # 模型结构概览
    print("\n模型结构:")
    print(model)
