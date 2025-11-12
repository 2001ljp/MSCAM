"""
SFAM (Spatial Feature Attention Module) 和 MSCA (Multi-Scale Channel Attention) 模块
用于图像分割任务的注意力机制模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 辅助类和函数
# =============================================================================

class GroupBatchnorm2d(nn.Module):
    """
    分组批量归一化层
    将通道分组进行批量归一化，减少计算复杂度
    
    Args:
        c_num (int): 输入通道数
        group_num (int): 分组数量，默认为16
        eps (float): 数值稳定性参数，默认为1e-10
    """
    def __init__(self, c_num: int, group_num: int = 16, eps: float = 1e-10):
        super().__init__()
        assert c_num >= group_num

        self.group_num = group_num
        self.gamma = nn.Parameter(torch.randn(c_num, 1, 1))  # 可学习的缩放参数
        self.beta = nn.Parameter(torch.zeros(c_num, 1, 1))   # 可学习的偏移参数
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.size()
        # 将特征图重塑为分组形式
        x = x.reshape(N, self.group_num, -1)
        # 计算每个组的均值和标准差
        mean = x.mean(dim=2, keepdim=True)
        std = x.std(dim=2, keepdim=True)
        # 标准化
        x = (x - mean) / (std + self.eps)
        # 重塑回原始形状
        x = x.reshape(N, C, H, W)
        # 应用可学习的缩放和偏移
        return x * self.gamma + self.beta


class DepthwiseSeparableConvolution(nn.Module):
    """
    深度可分离卷积
    将标准卷积分解为深度卷积和逐点卷积，减少参数量和计算量
    
    Args:
        in_ch (int): 输入通道数
        out_ch (int): 输出通道数
        kernel_size (int): 卷积核大小，默认为3
        stride (int): 步长，默认为1
        padding (int): 填充，默认为1
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # 深度卷积：每个输入通道独立卷积
        self.depthwise_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_ch  # 关键：groups=in_ch实现深度卷积
        )
        # 逐点卷积：1x1卷积进行通道间信息交换
        self.pointwise_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1
        )
        
    def forward(self, x):
        out = self.depthwise_conv(x)  # 深度卷积
        out = self.pointwise_conv(out)  # 逐点卷积
        return out


class h_sigmoid(nn.Module):
    """
    硬Sigmoid激活函数
    使用ReLU6实现硬Sigmoid，计算效率更高
    
    Args:
        inplace (bool): 是否就地操作，默认为True
    """
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    """
    硬Swish激活函数
    结合了Swish和硬Sigmoid的优点
    
    Args:
        inplace (bool): 是否就地操作，默认为True
    """
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


# =============================================================================
# SFAM模块相关组件
# =============================================================================

class SRM(nn.Module):
    """
    空间重构模块 (Spatial Reconstruction Module)
    通过门控机制分离有信息量和无信息量的特征，然后重构特征
    
    Args:
        oup_channels (int): 输出通道数
        gate_treshold (float): 门控阈值，默认为0.5
    """
    def __init__(self, oup_channels: int, gate_treshold: float = 0.5):
        super().__init__()
        
        # 批量归一化层
        self.bn = nn.BatchNorm2d(oup_channels)
        self.gate_treshold = gate_treshold
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 应用批量归一化
        bn_x = self.bn(x)
        
        # 计算权重
        reweights = self.sigmoid(bn_x)
        
        # 根据阈值分离有信息量和无信息量的特征
        info_mask = reweights >= self.gate_treshold      # W1(有信息量)
        noninfo_mask = reweights < self.gate_treshold    # W2(无信息量)
        
        x_1 = info_mask * x      # 有信息量特征
        x_2 = noninfo_mask * x   # 无信息量特征
        
        # 重构特征
        x = self.reconstruct(x_1, x_2)
        return x

    def reconstruct(self, x_1, x_2):
        """
        特征重构函数
        将有信息量和无信息量的特征进行交叉组合
        """
        # 将特征沿通道维度分成两半
        x_11, x_12 = torch.split(x_1, x_1.size(1) // 2, dim=1)
        x_21, x_22 = torch.split(x_2, x_2.size(1) // 2, dim=1)
        
        # 交叉组合：x_11 + x_22, x_12 + x_21
        return torch.cat([x_11 + x_22, x_12 + x_21], dim=1)


class CRM(nn.Module):
    """
    通道重构模块 (Channel Reconstruction Module)
    通过分组卷积和深度可分离卷积重构通道特征
    
    Args:
        op_channel (int): 操作通道数
        alpha (float): 上下通道分割比例，默认为1/2
        squeeze_radio (int): 压缩比例，默认为2
        group_size (int): 分组大小，默认为2
        group_kernel_size (int): 分组卷积核大小，默认为3
    """
    def __init__(self, op_channel: int, alpha: float = 1/2, squeeze_radio: int = 2, 
                 group_size: int = 2, group_kernel_size: int = 3):
        super().__init__()

        # 计算上下通道数
        self.up_channel = up_channel = int(alpha * op_channel)
        self.low_channel = low_channel = op_channel - up_channel
        
        # 压缩层：1x1卷积降维
        self.squeeze1 = nn.Conv2d(up_channel, up_channel // squeeze_radio, kernel_size=1, bias=False)
        self.squeeze2 = nn.Conv2d(low_channel, low_channel // squeeze_radio, kernel_size=1, bias=False)

        # 上层特征转换
        self.GWC = nn.Conv2d(up_channel // squeeze_radio, op_channel, 
                            kernel_size=group_kernel_size, stride=1, 
                            padding=group_kernel_size // 2, groups=group_size)
        self.PWC1 = nn.Conv2d(up_channel // squeeze_radio, op_channel, kernel_size=1, bias=False)
        self.DSC1 = DepthwiseSeparableConvolution(up_channel // squeeze_radio, op_channel)
        
        # 下层特征转换
        self.PWC2 = nn.Conv2d(low_channel // squeeze_radio, op_channel - low_channel // squeeze_radio, 
                             kernel_size=1, bias=False)
        self.DSC2 = DepthwiseSeparableConvolution(low_channel // squeeze_radio, low_channel // squeeze_radio)
        
        # 自适应平均池化
        self.advavg = nn.AdaptiveAvgPool2d(1)
        
    def forward(self, x):
        # 分割输入特征并降维
        up, low = torch.split(x, [self.up_channel, self.low_channel], dim=1)
        up, low = self.squeeze1(up), self.squeeze2(low)

        # 上层特征转换：分组卷积 + 深度可分离卷积
        Y1 = self.GWC(up) + self.DSC1(up)
        
        # 下层特征转换：逐点卷积 + 深度可分离卷积
        Y2 = torch.cat([self.PWC2(low), self.DSC2(low)], dim=1)

        # 特征融合
        out = torch.cat([Y1, Y2], dim=1)
        
        # 应用注意力机制
        attention = F.softmax(self.advavg(out), dim=1)
        out = attention * out
        
        # 最终输出
        out1, out2 = torch.split(out, out.size(1) // 2, dim=1)
        return out1 + out2


# =============================================================================
# SFAM主模块
# =============================================================================

class SFAM(nn.Module):
    """
    空间特征注意力模块 (Spatial Feature Attention Module)
    结合空间重构模块(SRM)和通道重构模块(CRM)的注意力机制
    
    Args:
        inp (int): 输入通道数
        oup (int): 输出通道数
        reduction (int): 降维比例，默认为32
    """
    def __init__(self, inp, oup, reduction=32):
        super().__init__()
        
        # 空间池化层：分别提取高度和宽度方向的全局信息
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # 高度方向池化
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # 宽度方向池化
        
        # 空间重构模块和通道重构模块
        self.sru = SRM(inp)  # 空间重构模块
        self.cru = CRM(inp)  # 通道重构模块
        
        # 计算中间通道数
        mip = max(8, inp // reduction)

        # 特征融合层
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_sigmoid()

        # 注意力权重生成层
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # 保存原始输入作为残差连接
        identity = x

        n, c, h, w = x.size()
        
        # 高度方向处理：池化 -> 空间重构
        x_h = self.sru(self.pool_h(x))
        
        # 宽度方向处理：池化 -> 转置 -> 通道重构 -> 转置回来
        x_w = self.cru(self.pool_w(x).permute(0, 1, 3, 2))

        # 特征融合
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        # 分离高度和宽度特征
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        # 生成注意力权重
        a_h = self.conv_h(x_h).sigmoid()  # 高度方向注意力
        a_w = self.conv_w(x_w).sigmoid()  # 宽度方向注意力

        # 应用注意力机制
        out = identity * a_w * a_h

        return out


# =============================================================================
# MSCA模块
# =============================================================================

class MSCA(nn.Module):
    """
    多尺度通道注意力模块 (Multi-Scale Channel Attention)
    使用不同尺度的卷积核提取多尺度特征，并结合通道注意力机制
    
    Args:
        dim (int): 输入特征维度
    """
    def __init__(self, dim):
        super().__init__()
        
        # 基础5x5深度卷积
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)

        # 第一组多尺度卷积：1x7和7x1
        self.conv0_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv0_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)

        # 第二组多尺度卷积：1x11和11x1
        self.conv1_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)

        # 第三组多尺度卷积：1x15和15x1
        self.conv2_1 = nn.Conv2d(dim, dim, (1, 15), padding=(0, 7), groups=dim)
        self.conv2_2 = nn.Conv2d(dim, dim, (15, 1), padding=(7, 0), groups=dim)

        # 特征融合层
        self.conv3 = nn.Conv2d(dim, dim, 1)
        
        # 批归一化和激活函数
        self.bn = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)
        
        # 通道注意力机制
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Conv2d(dim, max(dim//16, 4), 1),  # 降维，确保最小通道数
            nn.ReLU(inplace=True),
            nn.Conv2d(max(dim//16, 4), dim, 1),  # 升维
            nn.Sigmoid()  # 生成通道注意力权重
        )

    def forward(self, x):
        # 保存原始输入
        u = x.clone()
        
        # 基础特征提取
        attn = self.conv0(x)

        # 多尺度特征提取
        # 第一组：1x7和7x1卷积
        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)

        # 第二组：1x11和11x1卷积
        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)

        # 第三组：1x15和15x1卷积
        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)
        
        # 多尺度特征融合
        attn = attn + attn_0 + attn_1 + attn_2

        # 特征整合和归一化
        attn = self.act(self.bn(self.conv3(attn)))
        
        # 应用通道注意力
        channel_weight = self.channel_attention(attn)
        attn = attn * channel_weight

        # 与原始输入相乘，实现注意力加权
        return attn * u
