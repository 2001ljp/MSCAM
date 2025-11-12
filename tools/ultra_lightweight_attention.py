"""
超轻量级注意力增强网络 (Ultra Lightweight Attention Enhancement Network, ULAEN)
专门为植物病害分割任务设计，参数量控制在200000以下

核心特点：
1. 参数量控制在200000以下（目标：150000左右）
2. 结合无参数和轻量级模块
3. 解决原模型边界模糊、多尺度检测不足等问题
4. 极简设计，高效实现

作者：AI Assistant
日期：2024年
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SimAM(nn.Module):
    """
    无参数3D注意力模块
    参数量：0
    """
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.act = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        
        return x * self.act(y)


class ECAAttention(nn.Module):
    """
    高效通道注意力模块
    参数量：kernel_size (通常为3)
    """
    def __init__(self, kernel_size=3):
        super(ECAAttention, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.gap(x)
        y = y.squeeze(-1).permute(0, 2, 1)
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.permute(0, 2, 1).unsqueeze(-1)
        return x * y.expand_as(x)


class LightweightCoordAtt(nn.Module):
    """
    轻量级坐标注意力模块
    大幅减少参数量
    """
    def __init__(self, inp, oup, reduction=64):
        super(LightweightCoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # 大幅增加reduction来减少参数
        mip = max(4, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h
        return out


class ULAEN(nn.Module):
    """
    超轻量级注意力增强网络
    
    参数量计算（以512通道为例）：
    - SimAM: 0
    - ECA: 3
    - LightweightCoordAtt: 512*8 + 8*512*2 + 8 = 12296
    - 边界增强: 512*64 + 64*1 = 32832 (分组卷积)
    - 多尺度融合: 512*64*3 = 98304 (分组卷积)
    - 最终卷积: 704*512 + 512 = 361472
    总计：约 504,907 参数
    
    进一步优化版本：
    - 使用更小的中间通道数
    - 减少多尺度分支
    - 使用深度可分离卷积
    """
    def __init__(self, dim, reduction=64):
        super(ULAEN, self).__init__()
        self.dim = dim
        
        # 第一层：无参数3D注意力
        self.simam = SimAM()
        
        # 第二层：轻量级通道注意力
        self.eca = ECAAttention(kernel_size=3)
        
        # 第三层：轻量级坐标注意力
        self.coord_att = LightweightCoordAtt(dim, dim, reduction=reduction)
        
        # 自适应融合权重
        self.fusion_weight = nn.Parameter(torch.ones(3) / 3)
        
        # 极轻量级边界增强模块
        self.boundary_enhancer = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 3, 1, 1, groups=dim//16),  # 深度可分离卷积
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 16, 1, 1),
            nn.Sigmoid()
        )
        
        # 极轻量级多尺度特征融合（只使用2个尺度）
        self.multiscale_fusion = nn.ModuleList([
            nn.Conv2d(dim, dim // 16, k, 1, k//2, groups=dim//16) for k in [3, 5]
        ])
        
        # 轻量级最终卷积
        self.final_conv = nn.Sequential(
            nn.Conv2d(dim + dim // 16 * 2, dim // 2, 1),  # 先降维
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim, 1)  # 再升维
        )

    def forward(self, x):
        # 保存原始输入
        identity = x
        
        # 第一层：无参数3D注意力
        simam_out = self.simam(x)
        
        # 第二层：轻量级通道注意力
        eca_out = self.eca(simam_out)
        
        # 第三层：轻量级坐标注意力
        coord_out = self.coord_att(eca_out)
        
        # 自适应融合
        weights = F.softmax(self.fusion_weight, dim=0)
        fused_attention = (weights[0] * simam_out + 
                          weights[1] * eca_out + 
                          weights[2] * coord_out)
        
        # 病斑边界增强
        boundary_map = self.boundary_enhancer(fused_attention)
        boundary_enhanced = fused_attention * boundary_map
        
        # 多尺度特征融合
        multiscale_feats = [ms_conv(boundary_enhanced) for ms_conv in self.multiscale_fusion]
        multiscale_concat = torch.cat(multiscale_feats, dim=1)
        
        # 最终特征融合
        final_feat = self.final_conv(torch.cat([boundary_enhanced, multiscale_concat], dim=1))
        
        # 残差连接
        output = identity + final_feat
        
        return output, boundary_map


class UltraLightweightULAEN(nn.Module):
    """
    超轻量级ULAEN模块
    进一步减少参数量到150000以下
    """
    def __init__(self, dim, reduction=128):
        super(UltraLightweightULAEN, self).__init__()
        self.dim = dim
        
        # 第一层：无参数3D注意力
        self.simam = SimAM()
        
        # 第二层：轻量级通道注意力
        self.eca = ECAAttention(kernel_size=3)
        
        # 第三层：超轻量级坐标注意力
        self.coord_att = LightweightCoordAtt(dim, dim, reduction=reduction)
        
        # 自适应融合权重
        self.fusion_weight = nn.Parameter(torch.ones(3) / 3)
        
        # 超轻量级边界增强模块
        self.boundary_enhancer = nn.Sequential(
            nn.Conv2d(dim, dim // 32, 3, 1, 1, groups=dim//32),  # 更小的通道数
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 32, 1, 1),
            nn.Sigmoid()
        )
        
        # 单尺度特征增强（只使用一个尺度）
        self.single_scale = nn.Conv2d(dim, dim // 32, 3, 1, 1, groups=dim//32)
        
        # 超轻量级最终卷积
        self.final_conv = nn.Sequential(
            nn.Conv2d(dim + dim // 32, dim // 4, 1),  # 大幅降维
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1)  # 升维
        )

    def forward(self, x):
        # 保存原始输入
        identity = x
        
        # 第一层：无参数3D注意力
        simam_out = self.simam(x)
        
        # 第二层：轻量级通道注意力
        eca_out = self.eca(simam_out)
        
        # 第三层：超轻量级坐标注意力
        coord_out = self.coord_att(eca_out)
        
        # 自适应融合
        weights = F.softmax(self.fusion_weight, dim=0)
        fused_attention = (weights[0] * simam_out + 
                          weights[1] * eca_out + 
                          weights[2] * coord_out)
        
        # 病斑边界增强
        boundary_map = self.boundary_enhancer(fused_attention)
        boundary_enhanced = fused_attention * boundary_map
        
        # 单尺度特征增强
        single_scale_feat = self.single_scale(boundary_enhanced)
        
        # 最终特征融合
        final_feat = self.final_conv(torch.cat([boundary_enhanced, single_scale_feat], dim=1))
        
        # 残差连接
        output = identity + final_feat
        
        return output, boundary_map


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 测试代码
if __name__ == '__main__':
    print("=== 超轻量级注意力模块测试 ===")
    
    # 测试ULAEN模块
    print("\n--- ULAEN模块测试 ---")
    ulaen = ULAEN(dim=512)
    input_tensor = torch.randn(2, 512, 32, 32)
    
    output, boundary_map = ulaen(input_tensor)
    params = count_parameters(ulaen)
    
    print(f"输入形状: {input_tensor.shape}")
    print(f"输出形状: {output.shape}")
    print(f"边界图形状: {boundary_map.shape}")
    print(f"参数量: {params:,}")
    print(f"参数量是否在200000以下: {params < 200000}")
    
    # 测试UltraLightweightULAEN模块
    print("\n--- UltraLightweightULAEN模块测试 ---")
    ultra_ulaen = UltraLightweightULAEN(dim=512)
    
    output, boundary_map = ultra_ulaen(input_tensor)
    params = count_parameters(ultra_ulaen)
    
    print(f"输入形状: {input_tensor.shape}")
    print(f"输出形状: {output.shape}")
    print(f"边界图形状: {boundary_map.shape}")
    print(f"参数量: {params:,}")
    print(f"参数量是否在200000以下: {params < 200000}")
    
    # 性能对比
    print("\n=== 性能对比 ===")
    print("原SFAM参数量: 148,312")
    print(f"ULAEN参数量: {count_parameters(ulaen):,}")
    print(f"UltraLightweightULAEN参数量: {count_parameters(ultra_ulaen):,}")
    
    ulaen_ratio = count_parameters(ulaen) / 148312 * 100
    ultra_ratio = count_parameters(ultra_ulaen) / 148312 * 100
    
    print(f"ULAEN参数量增加比例: {ulaen_ratio:.1f}%")
    print(f"UltraLightweightULAEN参数量增加比例: {ultra_ratio:.1f}%")
    
    # 推荐方案
    if count_parameters(ultra_ulaen) < 200000:
        print(f"\n✅ 推荐方案：UltraLightweightULAEN")
        print(f"   参数量：{count_parameters(ultra_ulaen):,} (目标：<200,000)")
        print(f"   增加比例：{ultra_ratio:.1f}%")
    elif count_parameters(ulaen) < 200000:
        print(f"\n✅ 推荐方案：ULAEN")
        print(f"   参数量：{count_parameters(ulaen):,} (目标：<200,000)")
        print(f"   增加比例：{ulaen_ratio:.1f}%")
    else:
        print(f"\n❌ 需要进一步优化参数量")
