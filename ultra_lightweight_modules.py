import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class UltraLightBoundaryModule(nn.Module):
    """
    超轻量级边界感知模块
    基于深度可分离卷积，参数量极少
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 深度可分离卷积
        self.depth_conv = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.point_conv = nn.Conv2d(channels, channels//16, 1, bias=False)
        
        # 轻量级空间注意力
        self.spatial_conv = nn.Conv2d(2, 1, 3, 1, 1, bias=False)
        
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

class MinimalMultiScaleModule(nn.Module):
    """
    最小化多尺度模块
    只使用两个尺度，参数量极少
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 两个尺度的卷积
        self.conv1 = nn.Conv2d(channels, channels//8, 1, bias=False)  # 1x1卷积
        self.conv2 = nn.Conv2d(channels, channels//8, 3, 1, 1, bias=False)  # 3x3卷积
        
        # 特征融合
        self.fusion = nn.Conv2d(channels//4, channels, 1, bias=False)
        
    def forward(self, x):
        # 多尺度特征提取
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        
        # 特征融合
        fused_feat = torch.cat([feat1, feat2], dim=1)
        output = self.fusion(fused_feat)
        
        return x + output

class MicroChannelAttention(nn.Module):
    """
    微通道注意力模块
    基于ECA，参数量极少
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

class PlantDiseaseUltraLight(nn.Module):
    """
    植物病害分割超轻量级优化模块
    参数量控制在300K以下
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 三个超轻量级子模块
        self.boundary_module = UltraLightBoundaryModule(channels)
        self.multiscale_module = MinimalMultiScaleModule(channels)
        self.channel_attention = MicroChannelAttention(channels)
        
        # 轻量级融合
        self.fusion = nn.Conv2d(channels, channels, 1, bias=False)
        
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

# 方案二：基于现有模块的轻量级组合
class LightweightSFAMReplacement(nn.Module):
    """
    基于现有模块的轻量级SFAM替代方案
    结合EMA、ECA、ScConv等轻量级模块
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 使用EMA模块处理多尺度
        self.ema = EMA(channels)
        
        # 使用ECA模块处理通道注意力
        self.eca = ECA(channels)
        
        # 使用ScConv处理空间和通道冗余
        self.scconv = ScConv(channels)
        
        # 轻量级融合
        self.fusion = nn.Conv2d(channels, channels, 1, bias=False)
        
    def forward(self, x):
        # 三个分支处理
        ema_feat = self.ema(x)
        eca_feat = self.eca(x)
        scconv_feat = self.scconv(x)
        
        # 简单平均融合
        fused_feat = (ema_feat + eca_feat + scconv_feat) / 3
        
        # 最终融合
        output = self.fusion(fused_feat)
        
        return x + output

# 从现有模块中导入需要的类
class EMA(nn.Module):
    """指数移动平均模块"""
    def __init__(self, channels, factor=32):
        super().__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)
        
    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b, self.groups, -1, h, w)
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 2, 4, 3)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 2, 4, 3).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b, self.groups, -1, 1).permute(0, 2, 1, 3))
        x12 = x11.permute(0, 2, 1, 3).reshape(b, self.groups, 1, 1, 1)
        x21 = self.softmax(self.agp(x2).reshape(b, self.groups, -1, 1).permute(0, 2, 1, 3))
        x22 = x21.permute(0, 2, 1, 3).reshape(b, self.groups, 1, 1, 1)
        weights = (x12 + x22).sigmoid()
        return (group_x * weights).reshape(b, c, h, w)

class ECA(nn.Module):
    """高效通道注意力模块"""
    def __init__(self, channels, b=1, gamma=2):
        super().__init__()
        t = int(abs((math.log(channels, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)

class ScConv(nn.Module):
    """空间和通道重构卷积"""
    def __init__(self, op_channel, group_num=4, gate_treshold=0.5, alpha=1/2, squeeze_radio=2, group_size=2, group_kernel_size=3):
        super().__init__()
        self.SRU = SRU(op_channel, group_num=group_num, gate_treshold=gate_treshold)
        self.CRU = CRU(op_channel, alpha=alpha, squeeze_radio=squeeze_radio, group_size=group_size, group_kernel_size=group_kernel_size)
        
    def forward(self, x):
        x = self.SRU(x)
        x = self.CRU(x)
        return x

class GroupBatchnorm2d(nn.Module):
    def __init__(self, c_num, group_num=16, eps=1e-10):
        super(GroupBatchnorm2d, self).__init__()
        assert c_num >= group_num
        self.group_num = group_num
        self.weight = nn.Parameter(torch.randn(c_num, 1, 1))
        self.bias = nn.Parameter(torch.zeros(c_num, 1, 1))
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.size()
        x = x.view(N, self.group_num, -1)
        mean = x.mean(dim=2, keepdim=True)
        std = x.std(dim=2, keepdim=True)
        x = (x - mean) / (std + self.eps)
        x = x.view(N, C, H, W)
        return x * self.weight + self.bias

class SRU(nn.Module):
    def __init__(self, oup_channels, group_num=16, gate_treshold=0.5, torch_gn=False):
        super().__init__()
        self.gn = nn.GroupNorm(num_channels=oup_channels, num_groups=group_num) if torch_gn else GroupBatchnorm2d(c_num=oup_channels, group_num=group_num)
        self.gate_treshold = gate_treshold
        self.sigomid = nn.Sigmoid()

    def forward(self, x):
        gn_x = self.gn(x)
        w_gamma = self.gn.weight / torch.sum(self.gn.weight)
        w_gamma = w_gamma.view(1, -1, 1, 1)
        reweigts = self.sigomid(gn_x * w_gamma)
        info_mask = reweigts >= self.gate_treshold
        noninfo_mask = reweigts < self.gate_treshold
        x_1 = info_mask * gn_x
        x_2 = noninfo_mask * gn_x
        x = self.reconstruct(x_1, x_2)
        return x

    def reconstruct(self, x_1, x_2):
        x_11, x_12 = torch.split(x_1, x_1.size(1) // 2, dim=1)
        x_21, x_22 = torch.split(x_2, x_2.size(1) // 2, dim=1)
        return torch.cat([x_11 + x_22, x_12 + x_21], dim=1)

class CRU(nn.Module):
    def __init__(self, op_channel, alpha=1/2, squeeze_radio=2, group_size=2, group_kernel_size=3):
        super().__init__()
        self.up_channel = up_channel = int(alpha * op_channel)
        self.low_channel = low_channel = op_channel - up_channel
        self.squeeze1 = nn.Conv2d(up_channel, up_channel // squeeze_radio, kernel_size=1, bias=False)
        self.squeeze2 = nn.Conv2d(low_channel, low_channel // squeeze_radio, kernel_size=1, bias=False)
        self.GWC = nn.Conv2d(up_channel // squeeze_radio, op_channel, kernel_size=group_kernel_size, stride=1, padding=group_kernel_size // 2, groups=group_size)
        self.PWC1 = nn.Conv2d(up_channel // squeeze_radio, op_channel, kernel_size=1, bias=False)
        self.PWC2 = nn.Conv2d(low_channel // squeeze_radio, op_channel - low_channel // squeeze_radio, kernel_size=1, bias=False)
        self.advavg = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        up, low = torch.split(x, [self.up_channel, self.low_channel], dim=1)
        up, low = self.squeeze1(up), self.squeeze2(low)
        Y1 = self.GWC(up) + self.PWC1(up)
        Y2 = torch.cat([self.PWC2(low), low], dim=1)
        out = torch.cat([Y1, Y2], dim=1)
        out = F.softmax(self.advavg(out), dim=1) * out
        out1, out2 = torch.split(out, out.size(1) // 2, dim=1)
        return out1 + out2

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 测试代码
if __name__ == "__main__":
    print("=== 植物病害分割轻量级优化方案 ===\n")
    
    # 方案一：超轻量级模块
    print("方案一：超轻量级模块")
    model1 = PlantDiseaseUltraLight(channels=256)
    params1 = count_parameters(model1)
    print(f"参数量: {params1:,}")
    print(f"是否满足300K限制: {'✓' if params1 < 300000 else '✗'}")
    
    # 测试前向传播
    x = torch.randn(2, 256, 32, 32)
    output1 = model1(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output1.shape}")
    
    # 各子模块参数量分析
    print(f"\n各子模块参数量:")
    print(f"边界感知模块: {count_parameters(model1.boundary_module):,}")
    print(f"多尺度模块: {count_parameters(model1.multiscale_module):,}")
    print(f"通道注意力: {count_parameters(model1.channel_attention):,}")
    print(f"融合模块: {count_parameters(model1.fusion):,}")
    
    print("\n" + "="*50 + "\n")
    
    # 方案二：基于现有模块的组合
    print("方案二：基于现有模块的组合")
    model2 = LightweightSFAMReplacement(channels=256)
    params2 = count_parameters(model2)
    print(f"参数量: {params2:,}")
    print(f"是否满足300K限制: {'✓' if params2 < 300000 else '✗'}")
    
    # 测试前向传播
    output2 = model2(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output2.shape}")
    
    # 各子模块参数量分析
    print(f"\n各子模块参数量:")
    print(f"EMA模块: {count_parameters(model2.ema):,}")
    print(f"ECA模块: {count_parameters(model2.eca):,}")
    print(f"ScConv模块: {count_parameters(model2.scconv):,}")
    print(f"融合模块: {count_parameters(model2.fusion):,}")
    
    print("\n" + "="*50 + "\n")
    
    # 不同通道数的参数量对比
    print("不同通道数的参数量对比:")
    for channels in [64, 128, 256, 512]:
        test_model1 = PlantDiseaseUltraLight(channels)
        test_model2 = LightweightSFAMReplacement(channels)
        params1 = count_parameters(test_model1)
        params2 = count_parameters(test_model2)
        print(f"通道数 {channels}:")
        print(f"  方案一: {params1:,} 参数")
        print(f"  方案二: {params2:,} 参数")
        print(f"  方案一满足限制: {'✓' if params1 < 300000 else '✗'}")
        print(f"  方案二满足限制: {'✓' if params2 < 300000 else '✗'}")
        print()
