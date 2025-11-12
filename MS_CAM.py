import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSepConv(nn.Module):
    """深度可分离卷积（轻量化多尺度卷积基础）"""
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()
        self.depth = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride,
                               padding=padding, dilation=dilation, groups=in_ch, bias=False)
        self.point = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.depth(x)
        x = self.point(x)
        x = self.bn(x)
        return self.act(x)

class DynamicChannelAttention(nn.Module):
    """轻量动态通道注意力：GAP -> Bottleneck MLP -> scale"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, 1, bias=True)
        self.sig = nn.Sigmoid()
    def forward(self, x):
        # x: B,C,H,W -> context: B,C,1,1
        context = F.adaptive_avg_pool2d(x, 1)
        att = self.fc1(context)
        att = self.act(att)
        att = self.fc2(att)
        att = self.sig(att)
        return x * att  # 广播相乘

class MS_CAM(nn.Module):
    """
    Multi-Scale Context Attention Module (MS-CAM)
    - 输入: tensor (B, C, H, W)
    - 输出: tensor (B, C_out, H, W)  (默认保持通道不变)
    设计要点:
      * 并行多尺度深度可分离卷积分支 (k=3,k=5,dilated3)
      * 1x1 降维融合
      * 动态通道注意力分配不同尺度贡献
    建议: in_ch = 输出通道（若需变通道，可设置 out_channels）
    """
    def __init__(self, in_ch, out_ch=None, reduction=8, branch_channels=None):
        super().__init__()
        out_ch = out_ch or in_ch
        if branch_channels is None:
            branch_channels = max(8, in_ch // 2)  # 每个分支的输出通道较小以节省参数
        # 多尺度支路
        self.branch1 = DepthwiseSepConv(in_ch, branch_channels, kernel_size=3, padding=1)
        self.branch2 = DepthwiseSepConv(in_ch, branch_channels, kernel_size=5, padding=2)
        # dilation 支路，感受野更大但参数少
        self.branch3 = DepthwiseSepConv(in_ch, branch_channels, kernel_size=3, padding=2, dilation=2)
        # 可选的全局上下文支路 (GAP + FC -> broadcast)
        self.global_pool_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_channels, 1, bias=False),
            nn.ReLU(inplace=True)
        )
        # 融合和升维
        fused_channels = branch_channels * 4
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(fused_channels, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        # 动态通道注意力（放在融合后，进一步强调有用通道）
        self.dyn_att = DynamicChannelAttention(out_ch, reduction=reduction)

        # 为每个分支准备可学习的短尺度权重（标量）
        self.scale = nn.Parameter(torch.ones(3))  # learnable weights for branches

    def forward(self, x):
        b1 = self.branch1(x)  # B,bc,H,W
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        g  = self.global_pool_proj(x)
        # 广播全局特征到空间
        g = g.expand_as(b1)
        # 用可学习的 scale 标量（softmax 归一化）为分支加权
        scales = F.softmax(self.scale, dim=0)
        # 注意：scale 是对三个分支的，仅示例，global 使用 avg of scales 的一个份额
        fused = torch.cat([b1 * scales[0], b2 * scales[1], b3 * scales[2], g * (scales.sum()/3.)], dim=1)
        out = self.conv_fuse(fused)
        out = self.dyn_att(out)
        return out

# usage:
# ms_cam = MS_CAM(in_ch=64, out_ch=64)
# y = ms_cam(x)