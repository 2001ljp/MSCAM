"""
参数量对比测试脚本
"""
import torch
import torch.nn as nn
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 原始MSCA模块（简化版）
class OriginalMSCA(nn.Module):
    def __init__(self, in_channels=256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn(out)
        out = self.relu(out)
        out = self.conv2(out)
        return out + x

# 方案1：轻量级增强MSCA
class LightweightEnhancedMSCA(nn.Module):
    def __init__(self, in_channels=256):
        super().__init__()
        # 使用深度可分离卷积减少参数
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, in_channels, 1)
        
        # 轻量级注意力机制
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 4, in_channels),
            nn.Sigmoid()
        )
        
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        # 深度可分离卷积
        out = self.depthwise(x)
        out = self.pointwise(out)
        
        # 通道注意力
        b, c, h, w = out.shape
        attention = self.global_pool(out).view(b, c)
        attention = self.fc(attention).view(b, c, 1, 1)
        out = out * attention
        
        out = self.bn(out)
        out = self.relu(out)
        
        return out + x

# 方案2：高效多尺度MSCA
class EfficientMultiScaleMSCA(nn.Module):
    def __init__(self, in_channels=256):
        super().__init__()
        # 多尺度卷积（使用不同膨胀率）
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, 3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, in_channels // 2, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(in_channels, in_channels // 2, 3, padding=4, dilation=4)
        
        # 融合层
        self.fusion = nn.Conv2d(in_channels // 2 * 3, in_channels, 1)
        
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        # 多尺度特征提取
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        
        # 特征融合
        multi_scale = torch.cat([feat1, feat2, feat3], dim=1)
        out = self.fusion(multi_scale)
        
        out = self.bn(out)
        out = self.relu(out)
        
        return out + x

if __name__ == "__main__":
    print("=== 参数量对比测试 ===")
    
    # 创建模型
    original = OriginalMSCA(256)
    lightweight = LightweightEnhancedMSCA(256)
    efficient = EfficientMultiScaleMSCA(256)
    
    # 计算参数量
    orig_params = count_parameters(original)
    light_params = count_parameters(lightweight)
    efficient_params = count_parameters(efficient)
    
    print(f"原始MSCA参数量: {orig_params:,}")
    print(f"轻量级增强MSCA参数量: {light_params:,}")
    print(f"高效多尺度MSCA参数量: {efficient_params:,}")
    
    print(f"\n参数量对比:")
    print(f"轻量级增强MSCA vs 原始MSCA: {light_params/orig_params:.2f}x")
    print(f"高效多尺度MSCA vs 原始MSCA: {efficient_params/orig_params:.2f}x")
    
    # 测试前向传播
    x = torch.randn(1, 256, 64, 64)
    
    print(f"\n=== 功能测试 ===")
    print(f"输入形状: {x.shape}")
    
    # 测试原始模型
    out1 = original(x)
    print(f"原始MSCA输出形状: {out1.shape}")
    
    # 测试轻量级模型
    out2 = lightweight(x)
    print(f"轻量级增强MSCA输出形状: {out2.shape}")
    
    # 测试高效模型
    out3 = efficient(x)
    print(f"高效多尺度MSCA输出形状: {out3.shape}")
    
    print(f"\n=== 推荐方案 ===")
    if light_params <= orig_params * 1.2:  # 参数量增加不超过20%
        print("✅ 推荐方案1：轻量级增强MSCA")
        print("   - 参数量增加: {:.1f}%".format((light_params/orig_params - 1) * 100))
        print("   - 优势: 添加了通道注意力机制，提升特征表达能力")
        print("   - 适用: 需要轻微提升性能的场景")
    else:
        print("❌ 方案1参数量增加过多")
    
    if efficient_params <= orig_params * 1.5:  # 参数量增加不超过50%
        print("✅ 推荐方案2：高效多尺度MSCA")
        print("   - 参数量增加: {:.1f}%".format((efficient_params/orig_params - 1) * 100))
        print("   - 优势: 多尺度特征提取，更好的感受野")
        print("   - 适用: 需要处理不同尺度病斑的场景")
    else:
        print("❌ 方案2参数量增加过多")
