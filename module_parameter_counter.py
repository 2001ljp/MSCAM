#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块参数量计算和记录工具
用于计算和记录各种模块的参数量，便于模型优化和对比分析
"""

import torch
import torch.nn as nn
from collections import OrderedDict
import json
import os
from datetime import datetime

class ParameterCounter:
    """参数量计算器"""
    
    def __init__(self, record_file="module_parameters_record.json"):
        """
        初始化参数量计算器
        
        Args:
            record_file (str): 参数量记录文件路径
        """
        self.record_file = record_file
        self.records = self._load_records()
    
    def _load_records(self):
        """加载已有的参数量记录"""
        if os.path.exists(self.record_file):
            try:
                with open(self.record_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save_records(self):
        """保存参数量记录到文件"""
        with open(self.record_file, 'w', encoding='utf-8') as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)
    
    def count_parameters(self, model, module_name=None):
        """
        计算模型或模块的参数量
        
        Args:
            model (nn.Module): 要计算参数量的模型
            module_name (str): 模块名称，用于记录
            
        Returns:
            dict: 包含总参数量、可训练参数量等信息的字典
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # 计算参数量（以M为单位）
        total_params_m = total_params / 1e6
        trainable_params_m = trainable_params / 1e6
        
        result = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'total_parameters_m': round(total_params_m, 4),
            'trainable_parameters_m': round(trainable_params_m, 4),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        if module_name:
            self.records[module_name] = result
            self._save_records()
            print(f"✅ {module_name} 参数量已记录:")
            print(f"   总参数量: {total_params:,} ({total_params_m:.4f}M)")
            print(f"   可训练参数量: {trainable_params:,} ({trainable_params_m:.4f}M)")
        
        return result
    
    def get_module_summary(self, module_name):
        """获取指定模块的参数量摘要"""
        if module_name in self.records:
            record = self.records[module_name]
            return f"{module_name}: {record['total_parameters_m']:.4f}M 参数"
        return f"{module_name}: 未找到记录"
    
    def print_all_records(self):
        """打印所有记录的参数量"""
        if not self.records:
            print("📝 暂无参数量记录")
            return
        
        print("📊 模块参数量记录汇总:")
        print("=" * 60)
        for module_name, record in self.records.items():
            print(f"🔹 {module_name}")
            print(f"   总参数量: {record['total_parameters']:,} ({record['total_parameters_m']:.4f}M)")
            print(f"   可训练参数量: {record['trainable_parameters']:,} ({record['trainable_parameters_m']:.4f}M)")
            print(f"   记录时间: {record['timestamp']}")
            print("-" * 40)
    
    def compare_modules(self, module_names):
        """比较多个模块的参数量"""
        print("📈 模块参数量对比:")
        print("=" * 60)
        
        for name in module_names:
            if name in self.records:
                record = self.records[name]
                print(f"{name:20} | {record['total_parameters_m']:8.4f}M | {record['total_parameters']:>12,}")
            else:
                print(f"{name:20} | {'未记录':>8} | {'N/A':>12}")
        print("=" * 60)


def create_sfam_module():
    """创建SFAM模块用于参数量计算"""
    from tools.sfam_msca_modules import SFAM
    
    # 创建SFAM模块实例
    sfam = SFAM(
        inp=256,      # 输入通道数
        oup=256,      # 输出通道数
        reduction=32  # 降维比例
    )
    return sfam


def create_msca_module():
    """创建MSCA模块用于参数量计算"""
    from tools.sfam_msca_modules import MSCA
    
    # 创建MSCA模块实例
    msca = MSCA(
        dim=256  # 输入特征维度
    )
    return msca


def create_adsan_light_module():
    """创建ADSAN-Light模块用于参数量计算"""
    from tools.adsan_light_simple import ADSANLightSimple
    
    # 创建ADSAN-Light模块实例
    adsan_light = ADSANLightSimple(
        in_channels=256,  # 输入通道数
        num_classes=3,    # 病害类别数
        reduction=4       # 降维比例
    )
    return adsan_light


def create_ms_cam_module():
    """创建MS_CAM模块用于参数量计算"""
    # 直接在这里定义MS_CAM类，避免导入问题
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
    
    # 创建MS_CAM模块实例
    ms_cam = MS_CAM(
        in_ch=256,        # 输入通道数
        out_ch=256,       # 输出通道数
        reduction=8,      # 注意力降维比例
        branch_channels=128  # 分支通道数
    )
    return ms_cam


def main():
    """主函数：计算并记录SFAM和MSCA模块的参数量"""
    print("🚀 开始计算模块参数量...")
    
    # 创建参数量计算器
    counter = ParameterCounter()
    
    try:
        # 计算SFAM模块参数量
        print("\n📊 计算SFAM模块参数量...")
        sfam_module = create_sfam_module()
        counter.count_parameters(sfam_module, "SFAM")
        
        # 计算MSCA模块参数量
        print("\n📊 计算MSCA模块参数量...")
        msca_module = create_msca_module()
        counter.count_parameters(msca_module, "MSCA")
        
        # 计算ADSAN-Light模块参数量
        print("\n📊 计算ADSAN-Light模块参数量...")
        adsan_light_module = create_adsan_light_module()
        counter.count_parameters(adsan_light_module, "ADSAN-Light")
        
        # 计算MS_CAM模块参数量
        print("\n📊 计算MS_CAM模块参数量...")
        ms_cam_module = create_ms_cam_module()
        counter.count_parameters(ms_cam_module, "MS_CAM")
        
        # 显示所有记录
        print("\n" + "="*60)
        counter.print_all_records()
        
        # 对比四个模块
        print("\n" + "="*60)
        counter.compare_modules(["SFAM", "MSCA", "ADSAN-Light", "MS_CAM"])
        
        print(f"\n✅ 参数量记录已保存到: {counter.record_file}")
        
    except Exception as e:
        print(f"❌ 计算参数量时出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
