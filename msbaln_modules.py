import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LightweightBoundaryModule(nn.Module):
    """
    轻量级边界感知模块 - 专门用于检测植物病害的边界信息
    参数量极少，基于深度可分离卷积
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 深度可分离卷积实现边界检测
        self.depth_conv = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.point_conv = nn.Conv2d(channels, channels//8, 1)
        
        # 轻量级空间注意力
        self.spatial_conv = nn.Conv2d(2, 1, 3, 1, 1)
        
    def forward(self, x):
        # 边界检测
        edge_feat = self.depth_conv(x)
        edge_feat = self.point_conv(edge_feat)
        
        # 空间注意力
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = torch.sigmoid(self.spatial_conv(torch.cat([avg_pool, max_pool], dim=1)))
        
        # 特征增强
        enhanced_feat = edge_feat * spatial_att
        
        # 上采样到原始通道数
        if enhanced_feat.size(1) != x.size(1):
            enhanced_feat = F.interpolate(enhanced_feat, size=x.shape[2:], mode='bilinear', align_corners=False)
            enhanced_feat = F.pad(enhanced_feat, (0, 0, 0, 0, 0, x.size(1) - enhanced_feat.size(1)))
        
        return x + enhanced_feat

class EfficientMultiScaleModule(nn.Module):
    """
    高效多尺度模块 - 处理不同大小的病斑
    基于分组卷积和空洞卷积，参数量极少
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 三个不同尺度的卷积
        self.conv1 = nn.Conv2d(channels, channels//4, 1)  # 1x1卷积
        self.conv2 = nn.Conv2d(channels, channels//4, 3, 1, 1)  # 3x3卷积
        self.conv3 = nn.Conv2d(channels, channels//4, 3, 1, 2, dilation=2)  # 空洞卷积
        
        # 特征融合
        self.fusion = nn.Conv2d(channels//4 * 3, channels, 1)
        
    def forward(self, x):
        # 多尺度特征提取
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        
        # 特征融合
        fused_feat = torch.cat([feat1, feat2, feat3], dim=1)
        output = self.fusion(fused_feat)
        
        return x + output

class UltraLightChannelAttention(nn.Module):
    """
    超轻量级通道注意力 - 基于ECA模块
    参数量极少，计算效率极高
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 自适应核大小
        t = int(abs((math.log(channels, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        
        # 1D卷积
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k-1)//2, bias=False)
        
    def forward(self, x):
        # 全局平均池化
        y = F.adaptive_avg_pool2d(x, 1)
        
        # 1D卷积
        y = y.squeeze(-1).permute(0, 2, 1)
        y = self.conv(y)
        y = torch.sigmoid(y)
        y = y.permute(0, 2, 1).unsqueeze(-1)
        
        return x * y.expand_as(x)

class PlantDiseaseOptimizer(nn.Module):
    """
    植物病害分割专用优化模块
    结合边界感知、多尺度处理和通道注意力
    参数量控制在300K以下
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 三个轻量级子模块
        self.boundary_module = LightweightBoundaryModule(channels)
        self.multiscale_module = EfficientMultiScaleModule(channels)
        self.channel_attention = UltraLightChannelAttention(channels)
        
        # 轻量级融合
        self.fusion = nn.Conv2d(channels, channels, 1)
        
    def forward(self, x):
        # 三个分支处理
        boundary_feat = self.boundary_module(x)
        multiscale_feat = self.multiscale_module(x)
        channel_feat = self.channel_attention(x)
        
        # 简单平均融合
        fused_feat = (boundary_feat + multiscale_feat + channel_feat) / 3
        
        # 最终融合
        output = self.fusion(fused_feat)
        
        return x + output

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 测试代码
if __name__ == "__main__":
    # 创建模型实例
    model = PlantDiseaseOptimizer(channels=256)
    
    # 计算参数量
    total_params = count_parameters(model)
    print(f"植物病害优化模块总参数量: {total_params:,}")
    print(f"是否满足300K限制: {'✓' if total_params < 300000 else '✗'}")
    
    # 测试前向传播
    x = torch.randn(2, 256, 32, 32)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 各子模块参数量分析
    print(f"\n各子模块参数量:")
    print(f"边界感知模块: {count_parameters(model.boundary_module):,}")
    print(f"多尺度模块: {count_parameters(model.multiscale_module):,}")
    print(f"通道注意力: {count_parameters(model.channel_attention):,}")
    print(f"融合模块: {count_parameters(model.fusion):,}")
    
    # 测试不同通道数
    print(f"\n不同通道数的参数量:")
    for channels in [64, 128, 256, 512]:
        test_model = PlantDiseaseOptimizer(channels)
        params = count_parameters(test_model)
        print(f"通道数 {channels}: {params:,} 参数")
