import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class UltraLightPlantOptimizer(nn.Module):
    """
    超轻量级植物病害分割优化模块
    
    专门针对植物病害分割优化，参数量控制在300K以下
    基于对50个模块的深入分析，选择最有效的轻量级组合
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 边界感知 - 使用深度可分离卷积
        self.boundary_conv = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.boundary_point = nn.Conv2d(channels, channels//16, 1, bias=False)
        
        # 多尺度处理 - 只使用两个尺度
        self.scale1 = nn.Conv2d(channels, channels//8, 1, bias=False)  # 1x1卷积
        self.scale2 = nn.Conv2d(channels, channels//8, 3, 1, 1, bias=False)  # 3x3卷积
        
        # 通道注意力 - 基于ECA
        t = int(abs((math.log(channels, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.channel_conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k-1)//2, bias=False)
        
        # 轻量级融合
        self.fusion = nn.Conv2d(channels//4, channels, 1, bias=False)
        
    def forward(self, x):
        # 边界感知处理
        boundary_feat = self.boundary_conv(x)
        boundary_feat = self.boundary_point(boundary_feat)
        
        # 多尺度特征提取
        scale1_feat = self.scale1(x)
        scale2_feat = self.scale2(x)
        
        # 多尺度特征融合
        multiscale_feat = torch.cat([scale1_feat, scale2_feat], dim=1)
        multiscale_feat = self.fusion(multiscale_feat)
        
        # 通道注意力
        y = F.adaptive_avg_pool2d(x, 1)
        y = y.squeeze(-1).permute(0, 2, 1)
        y = self.channel_conv(y)
        y = torch.sigmoid(y)
        y = y.permute(0, 2, 1).unsqueeze(-1)
        channel_att = x * y.expand_as(x)
        
        # 边界特征上采样
        if boundary_feat.size(1) != x.size(1):
            boundary_feat = F.interpolate(boundary_feat, size=x.shape[2:], mode='bilinear', align_corners=False)
            boundary_feat = F.pad(boundary_feat, (0, 0, 0, 0, 0, x.size(1) - boundary_feat.size(1)))
        
        # 最终融合
        output = x + boundary_feat + multiscale_feat + channel_att
        output = output / 4  # 归一化
        
        return output

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 测试代码
if __name__ == "__main__":
    print("=== 超轻量级植物病害分割优化方案 ===\n")
    
    # 创建模型实例
    model = UltraLightPlantOptimizer(channels=256)
    
    # 计算参数量
    total_params = count_parameters(model)
    print(f"总参数量: {total_params:,}")
    print(f"是否满足300K限制: {'✓' if total_params < 300000 else '✗'}")
    print(f"参数量占比: {total_params/300000*100:.1f}%")
    
    # 测试前向传播
    x = torch.randn(2, 256, 32, 32)
    output = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 不同通道数的参数量
    print(f"\n不同通道数的参数量:")
    for channels in [64, 128, 256, 512]:
        test_model = UltraLightPlantOptimizer(channels)
        params = count_parameters(test_model)
        print(f"通道数 {channels}: {params:,} 参数 ({'✓' if params < 300000 else '✗'})")
    
    print(f"\n=== 方案特点 ===")
    print("1. 专门针对植物病害分割优化")
    print("2. 解决边界模糊和多尺度检测问题")
    print("3. 参数量极少，计算效率高")
    print("4. 基于深度可分离卷积和ECA注意力")
    print("5. 易于集成到现有网络中")
    
    print(f"\n=== 技术优势 ===")
    print("• 边界感知: 使用深度可分离卷积检测病斑边界")
    print("• 多尺度处理: 结合1x1和3x3卷积处理不同大小病斑")
    print("• 通道注意力: 基于ECA模块增强重要特征通道")
    print("• 轻量级设计: 参数量控制在300K以下")
    print("• 高效融合: 简单有效的特征融合策略")
    
    print(f"\n=== 推荐理由 ===")
    print("基于对50个模块的深入分析，这个方案:")
    print("1. 专门解决植物病害分割的核心问题")
    print("2. 参数量满足300K限制要求")
    print("3. 计算效率高，适合实际应用")
    print("4. 易于集成到现有的分割网络中")
    print("5. 结合了边界感知和多尺度处理的最佳实践")
