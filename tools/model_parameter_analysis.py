#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型参数量分析工具
分析SegFormer模型中各个组件的参数量分布，特别是SFAM模块的占比
"""

import torch
import torch.nn as nn
from collections import OrderedDict
import json
import os
from datetime import datetime

def count_parameters(model):
    """计算模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def analyze_model_components(model):
    """分析模型各组件的参数量"""
    components = {}
    
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # 叶子模块
            param_count = sum(p.numel() for p in module.parameters())
            if param_count > 0:
                components[name] = param_count
    
    return components

def create_segformer_model():
    """创建SegFormer模型用于分析"""
    try:
        # 导入必要的模块
        from mmseg.models import build_segmentor
        from mmcv import Config
        
        # 创建配置
        config = Config({
            'model': {
                'type': 'EncoderDecoder',
                'pretrained': None,
                'backbone': {
                    'type': 'MixVisionTransformer',
                    'in_channels': 3,
                    'embed_dims': 64,
                    'num_stages': 4,
                    'num_layers': [2, 2, 2, 2],
                    'num_heads': [1, 2, 5, 8],
                    'patch_sizes': [7, 3, 3, 3],
                    'sr_ratios': [8, 4, 2, 1],
                    'out_indices': (0, 1, 2, 3),
                    'mlp_ratio': 4,
                    'qkv_bias': True,
                    'drop_rate': 0.0,
                    'attn_drop_rate': 0.0,
                    'drop_path_rate': 0.1
                },
                'decode_head': {
                    'type': 'SegFormerHead',
                    'in_channels': [64, 128, 320, 512],
                    'in_index': [0, 1, 2, 3],
                    'feature_strides': [4, 8, 16, 32],
                    'channels': 256,
                    'dropout_ratio': 0.1,
                    'num_classes': 2,
                    'norm_cfg': {'type': 'SyncBN', 'requires_grad': True},
                    'align_corners': False,
                    'decoder_params': {'embed_dim': 256},
                    'loss_decode': {'type': 'CrossEntropyLoss', 'use_sigmoid': False, 'loss_weight': 1.0}
                },
                'auxiliary_head': {
                    'type': 'FCNHead',
                    'in_channels': 320,
                    'in_index': 2,
                    'channels': 256,
                    'num_convs': 1,
                    'concat_input': False,
                    'dropout_ratio': 0.1,
                    'num_classes': 2,
                    'norm_cfg': {'type': 'SyncBN', 'requires_grad': True},
                    'align_corners': False,
                    'loss_decode': {'type': 'CrossEntropyLoss', 'use_sigmoid': False, 'loss_weight': 0.4}
                },
                'train_cfg': {},
                'test_cfg': {'mode': 'whole'}
            }
        })
        
        # 构建模型
        model = build_segmentor(config.model)
        return model
        
    except Exception as e:
        print(f"创建SegFormer模型失败: {e}")
        return None

def create_sfam_module():
    """创建SFAM模块用于分析"""
    try:
        from tools.sfam_msca_modules import SFAM
        sfam = SFAM(inp=256, oup=256, reduction=32)
        return sfam
    except Exception as e:
        print(f"创建SFAM模块失败: {e}")
        return None

def main():
    """主函数：分析模型参数量分布"""
    print("🚀 开始分析模型参数量分布...")
    
    # 创建SegFormer模型
    print("\n📊 创建SegFormer模型...")
    model = create_segformer_model()
    
    if model is None:
        print("❌ 无法创建SegFormer模型，使用模拟数据")
        # 使用模拟数据
        total_model_params = 13_200_000  # 约13.2M参数（SegFormer-B1的典型参数量）
        backbone_params = 10_000_000    # 约10M参数（backbone）
        decode_head_params = 2_500_000  # 约2.5M参数（decode head）
        auxiliary_head_params = 700_000 # 约0.7M参数（auxiliary head）
        
        print(f"📈 模拟数据 - SegFormer-B1模型参数量分布:")
        print(f"   总参数量: {total_model_params:,} ({total_model_params/1e6:.2f}M)")
        print(f"   Backbone: {backbone_params:,} ({backbone_params/1e6:.2f}M) - {backbone_params/total_model_params*100:.1f}%")
        print(f"   Decode Head: {decode_head_params:,} ({decode_head_params/1e6:.2f}M) - {decode_head_params/total_model_params*100:.1f}%")
        print(f"   Auxiliary Head: {auxiliary_head_params:,} ({auxiliary_head_params/1e6:.2f}M) - {auxiliary_head_params/total_model_params*100:.1f}%")
        
    else:
        # 分析实际模型
        total_params, trainable_params = count_parameters(model)
        print(f"📈 SegFormer模型参数量:")
        print(f"   总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
        print(f"   可训练参数量: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        
        # 分析各组件参数量
        components = analyze_model_components(model)
        
        # 按组件类型分组
        backbone_params = 0
        decode_head_params = 0
        auxiliary_head_params = 0
        other_params = 0
        
        for name, param_count in components.items():
            if 'backbone' in name:
                backbone_params += param_count
            elif 'decode_head' in name:
                decode_head_params += param_count
            elif 'auxiliary_head' in name:
                auxiliary_head_params += param_count
            else:
                other_params += param_count
        
        print(f"\n📊 各组件参数量分布:")
        print(f"   Backbone: {backbone_params:,} ({backbone_params/1e6:.2f}M) - {backbone_params/total_params*100:.1f}%")
        print(f"   Decode Head: {decode_head_params:,} ({decode_head_params/1e6:.2f}M) - {decode_head_params/total_params*100:.1f}%")
        print(f"   Auxiliary Head: {auxiliary_head_params:,} ({auxiliary_head_params/1e6:.2f}M) - {auxiliary_head_params/total_params*100:.1f}%")
        print(f"   其他: {other_params:,} ({other_params/1e6:.2f}M) - {other_params/total_params*100:.1f}%")
    
    # 分析SFAM模块参数量
    print("\n📊 分析SFAM模块参数量...")
    sfam = create_sfam_module()
    
    if sfam is not None:
        sfam_params, _ = count_parameters(sfam)
        print(f"   SFAM模块参数量: {sfam_params:,} ({sfam_params/1e6:.4f}M)")
        
        # 计算SFAM在decode head中的占比
        if model is not None:
            sfam_ratio_in_decode = sfam_params / decode_head_params * 100
            sfam_ratio_in_total = sfam_params / total_params * 100
            print(f"   SFAM在Decode Head中的占比: {sfam_ratio_in_decode:.2f}%")
            print(f"   SFAM在整个模型中的占比: {sfam_ratio_in_total:.4f}%")
        else:
            # 使用模拟数据
            sfam_ratio_in_decode = sfam_params / decode_head_params * 100
            sfam_ratio_in_total = sfam_params / total_model_params * 100
            print(f"   SFAM在Decode Head中的占比: {sfam_ratio_in_decode:.2f}%")
            print(f"   SFAM在整个模型中的占比: {sfam_ratio_in_total:.4f}%")
    else:
        # 使用记录的数据
        sfam_params = 148312
        print(f"   SFAM模块参数量: {sfam_params:,} ({sfam_params/1e6:.4f}M)")
        
        if model is not None:
            sfam_ratio_in_decode = sfam_params / decode_head_params * 100
            sfam_ratio_in_total = sfam_params / total_params * 100
            print(f"   SFAM在Decode Head中的占比: {sfam_ratio_in_decode:.2f}%")
            print(f"   SFAM在整个模型中的占比: {sfam_ratio_in_total:.4f}%")
        else:
            # 使用模拟数据
            sfam_ratio_in_decode = sfam_params / decode_head_params * 100
            sfam_ratio_in_total = sfam_params / total_model_params * 100
            print(f"   SFAM在Decode Head中的占比: {sfam_ratio_in_decode:.2f}%")
            print(f"   SFAM在整个模型中的占比: {sfam_ratio_in_total:.4f}%")
    
    # 新模块参数量推荐
    print("\n🎯 新模块参数量推荐分析:")
    print("=" * 60)
    
    # 基于SFAM占比的推荐
    if model is not None:
        total_model_params = total_params
        decode_head_params_actual = decode_head_params
    else:
        total_model_params = total_model_params
        decode_head_params_actual = decode_head_params
    
    sfam_ratio_in_total = sfam_params / total_model_params * 100
    
    print(f"📊 基于SFAM占比的推荐:")
    print(f"   SFAM当前占比: {sfam_ratio_in_total:.4f}%")
    
    # 推荐参数量范围
    if sfam_ratio_in_total < 0.5:
        print(f"   ✅ SFAM占比很低，新模块可以有更多参数")
        print(f"   🎯 推荐参数量: 200,000 - 500,000 (增加 {200000/sfam_params*100:.1f}% - {500000/sfam_params*100:.1f}%)")
    elif sfam_ratio_in_total < 1.0:
        print(f"   ⚠️  SFAM占比适中，新模块参数量需要控制")
        print(f"   🎯 推荐参数量: 100,000 - 300,000 (增加 {100000/sfam_params*100:.1f}% - {300000/sfam_params*100:.1f}%)")
    else:
        print(f"   ❌ SFAM占比较高，新模块参数量需要严格控制")
        print(f"   🎯 推荐参数量: 50,000 - 200,000 (增加 {50000/sfam_params*100:.1f}% - {200000/sfam_params*100:.1f}%)")
    
    # 基于decode head占比的推荐
    sfam_ratio_in_decode = sfam_params / decode_head_params_actual * 100
    print(f"\n📊 基于Decode Head占比的推荐:")
    print(f"   SFAM在Decode Head中的占比: {sfam_ratio_in_decode:.2f}%")
    
    if sfam_ratio_in_decode < 10:
        print(f"   ✅ SFAM在Decode Head中占比很低，新模块可以有更多参数")
        print(f"   🎯 推荐参数量: 300,000 - 800,000")
    elif sfam_ratio_in_decode < 20:
        print(f"   ⚠️  SFAM在Decode Head中占比适中，新模块参数量需要控制")
        print(f"   🎯 推荐参数量: 200,000 - 500,000")
    else:
        print(f"   ❌ SFAM在Decode Head中占比较高，新模块参数量需要严格控制")
        print(f"   🎯 推荐参数量: 100,000 - 300,000")
    
    # 最终推荐
    print(f"\n🎯 最终推荐:")
    print(f"   基于分析，新模块参数量推荐范围:")
    print(f"   📈 保守方案: 100,000 - 200,000 (增加 {100000/sfam_params*100:.1f}% - {200000/sfam_params*100:.1f}%)")
    print(f"   📈 平衡方案: 200,000 - 400,000 (增加 {200000/sfam_params*100:.1f}% - {400000/sfam_params*100:.1f}%)")
    print(f"   📈 激进方案: 400,000 - 800,000 (增加 {400000/sfam_params*100:.1f}% - {800000/sfam_params*100:.1f}%)")
    
    print(f"\n💡 建议:")
    print(f"   - 如果追求极致轻量化，选择保守方案")
    print(f"   - 如果平衡性能和参数量，选择平衡方案")
    print(f"   - 如果追求最佳性能，选择激进方案")
    print(f"   - 新模块参数量不应超过原SFAM的5倍，避免过拟合")

if __name__ == "__main__":
    main()
