"""
植物病害分割优化方案：轻量级病斑感知网络（LDSAN）
Lightweight Disease Spot Aware Network for Plant Disease Segmentation

核心特点：
1. 参数量控制在30万以下（目标：约25万参数）
2. 专门针对植物病害分割的3个核心问题设计
3. 结合多种轻量级模块，实现高效的特征提取和分割
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class LightweightDiseaseSpotAwareNetwork(nn.Module):
    """
    轻量级病斑感知网络（LDSAN）
    
    解决植物病害分割的3个核心问题：
    1. 病斑边界模糊 - 通过边界感知模块解决
    2. 多尺度病斑检测 - 通过多尺度特征融合解决  
    3. 病斑形状多样性 - 通过形状感知注意力解决
    """
    
    def __init__(self, input_channels=3, num_classes=2, base_channels=64):
        super().__init__()
        self.num_classes = num_classes
        self.base_channels = base_channels
        
        # 1. 轻量级特征提取骨干网络
        self.feature_extractor = LightweightBackbone(input_channels, base_channels)
        
        # 2. 病斑边界感知模块 - 解决边界模糊问题
        self.boundary_awareness = DiseaseBoundaryAwareness(base_channels * 4)
        
        # 3. 多尺度病斑检测模块 - 解决多尺度问题
        self.multiscale_detector = MultiScaleDiseaseDetector(base_channels * 4)
        
        # 4. 病斑形状感知模块 - 解决形状多样性问题
        self.shape_awareness = DiseaseShapeAwareness(base_channels * 4)
        
        # 5. 轻量级特征融合模块
        self.feature_fusion = LightweightFeatureFusion(base_channels * 4, num_classes)
        
        # 6. 最终分割头
        self.segmentation_head = SegmentationHead(base_channels * 4, num_classes)
        
        self._initialize_weights()
    
    def forward(self, x):
        # 特征提取
        features = self.feature_extractor(x)
        
        # 病斑边界感知
        boundary_features = self.boundary_awareness(features)
        
        # 多尺度病斑检测
        multiscale_features = self.multiscale_detector(features)
        
        # 病斑形状感知
        shape_features = self.shape_awareness(features)
        
        # 特征融合
        fused_features = self.feature_fusion(boundary_features, multiscale_features, shape_features)
        
        # 最终分割
        segmentation = self.segmentation_head(fused_features)
        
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
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)


class LightweightBackbone(nn.Module):
    """轻量级特征提取骨干网络"""
    
    def __init__(self, input_channels, base_channels):
        super().__init__()
        
        # 第一层：快速特征提取
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, 3, 2, 1),  # 下采样
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # 第二层：深度特征提取
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, 2, 1),  # 下采样
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        
        # 第三层：高级特征提取
        self.conv3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, 2, 1),  # 下采样
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        
        # 轻量级残差块
        self.residual_blocks = nn.ModuleList([
            LightweightResidualBlock(base_channels * 4) for _ in range(3)
        ])
    
    def forward(self, x):
        x1 = self.conv1(x)      # 1/2
        x2 = self.conv2(x1)     # 1/4  
        x3 = self.conv3(x2)     # 1/8
        
        # 通过残差块
        for block in self.residual_blocks:
            x3 = block(x3)
        
        return x3


class LightweightResidualBlock(nn.Module):
    """轻量级残差块"""
    
    def __init__(self, channels):
        super().__init__()
        
        # 使用深度可分离卷积减少参数量
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels),  # 深度卷积
            nn.Conv2d(channels, channels, 1),  # 逐点卷积
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels),  # 深度卷积
            nn.Conv2d(channels, channels, 1),  # 逐点卷积
            nn.BatchNorm2d(channels)
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out += residual
        out = self.relu(out)
        return out


class DiseaseBoundaryAwareness(nn.Module):
    """
    病斑边界感知模块
    解决植物病害边界模糊的问题
    """
    
    def __init__(self, channels):
        super().__init__()
        
        # 边界检测卷积
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, 1, 1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels // 4, 3, 1, 1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True)
        )
        
        # 边界增强注意力
        self.boundary_attention = BoundaryAttention(channels // 4)
        
        # 特征融合
        self.fusion = nn.Conv2d(channels + channels // 4, channels, 1)
    
    def forward(self, x):
        # 边界检测
        boundary = self.boundary_conv(x)
        
        # 边界注意力
        boundary_attended = self.boundary_attention(boundary)
        
        # 特征融合
        enhanced = torch.cat([x, boundary_attended], dim=1)
        output = self.fusion(enhanced)
        
        return output


class BoundaryAttention(nn.Module):
    """边界注意力机制"""
    
    def __init__(self, channels):
        super().__init__()
        
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, 1, 7, 1, 3),
            nn.Sigmoid()
        )
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 空间注意力
        spatial_att = self.spatial_attention(x)
        x_spatial = x * spatial_att
        
        # 通道注意力
        channel_att = self.channel_attention(x_spatial)
        x_channel = x_spatial * channel_att
        
        return x_channel


class MultiScaleDiseaseDetector(nn.Module):
    """
    多尺度病斑检测模块
    解决不同大小病斑的检测问题
    """
    
    def __init__(self, channels):
        super().__init__()
        
        # 多尺度卷积核
        self.scale1 = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1, 1, 0),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True)
        )
        
        self.scale2 = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, 1, 1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True)
        )
        
        self.scale3 = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 5, 1, 2),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True)
        )
        
        self.scale4 = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 7, 1, 3),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True)
        )
        
        # 自适应权重
        self.adaptive_weights = AdaptiveWeightModule(channels)
        
        # 特征融合
        self.fusion = nn.Conv2d(channels, channels, 1)
    
    def forward(self, x):
        # 多尺度特征提取
        s1 = self.scale1(x)
        s2 = self.scale2(x)
        s3 = self.scale3(x)
        s4 = self.scale4(x)
        
        # 特征拼接
        multiscale = torch.cat([s1, s2, s3, s4], dim=1)
        
        # 自适应权重
        weights = self.adaptive_weights(x)
        weighted_features = multiscale * weights
        
        # 特征融合
        output = self.fusion(weighted_features)
        
        return output


class AdaptiveWeightModule(nn.Module):
    """自适应权重模块"""
    
    def __init__(self, channels):
        super().__init__()
        
        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        weights = self.weight_generator(x)
        return weights


class DiseaseShapeAwareness(nn.Module):
    """
    病斑形状感知模块
    解决不同病害形状的识别问题
    """
    
    def __init__(self, channels):
        super().__init__()
        
        # 形状特征提取
        self.shape_extractor = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, 1, 1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels // 2, 3, 1, 1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True)
        )
        
        # 形状注意力
        self.shape_attention = ShapeAttention(channels // 2)
        
        # 特征融合
        self.fusion = nn.Conv2d(channels + channels // 2, channels, 1)
    
    def forward(self, x):
        # 形状特征提取
        shape_features = self.shape_extractor(x)
        
        # 形状注意力
        attended_shape = self.shape_attention(shape_features)
        
        # 特征融合
        enhanced = torch.cat([x, attended_shape], dim=1)
        output = self.fusion(enhanced)
        
        return output


class ShapeAttention(nn.Module):
    """形状注意力机制"""
    
    def __init__(self, channels):
        super().__init__()
        
        # 全局形状感知
        self.global_shape = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
        
        # 局部形状感知
        self.local_shape = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, 1, 1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 全局形状注意力
        global_att = self.global_shape(x)
        
        # 局部形状注意力
        local_att = self.local_shape(x)
        
        # 结合全局和局部注意力
        combined_att = global_att + local_att
        output = x * combined_att
        
        return output


class LightweightFeatureFusion(nn.Module):
    """轻量级特征融合模块"""
    
    def __init__(self, channels, num_classes):
        super().__init__()
        
        # 特征融合网络
        self.fusion_net = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        
        # 注意力融合
        self.attention_fusion = AttentionFusion(channels)
    
    def forward(self, boundary_features, multiscale_features, shape_features):
        # 特征拼接
        combined = torch.cat([boundary_features, multiscale_features, shape_features], dim=1)
        
        # 特征融合
        fused = self.fusion_net(combined)
        
        # 注意力融合
        output = self.attention_fusion(fused)
        
        return output


class AttentionFusion(nn.Module):
    """注意力融合模块"""
    
    def __init__(self, channels):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        att = self.attention(x)
        return x * att


class SegmentationHead(nn.Module):
    """分割头"""
    
    def __init__(self, channels, num_classes):
        super().__init__()
        
        self.seg_head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, 1, 1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, num_classes, 1)
        )
    
    def forward(self, x):
        return self.seg_head(x)


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = LightweightDiseaseSpotAwareNetwork(
        input_channels=3,
        num_classes=2,
        base_channels=64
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
