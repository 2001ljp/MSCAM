#!/usr/bin/env python3
"""
测试MS_CAM模块在SegFormer中的集成
验证模块是否能正确初始化和前向传播
"""

import torch
import torch.nn as nn
import sys
import os

# 添加路径以便导入模块
sys.path.append(os.path.dirname(__file__))

def test_ms_cam_module():
    """测试MS_CAM模块的基本功能"""
    print("=== 测试MS_CAM模块 ===")
    
    try:
        from MS_CAM import MS_CAM
        
        # 测试参数
        batch_size = 2
        channels = 768  # SegFormer的embedding_dim
        height, width = 32, 32
        
        # 创建测试输入
        x = torch.randn(batch_size, channels, height, width)
        print(f"输入张量形状: {x.shape}")
        
        # 创建MS_CAM模块
        ms_cam = MS_CAM(
            in_ch=channels,
            out_ch=channels,
            reduction=8,
            branch_channels=None
        )
        
        # 前向传播
        output = ms_cam(x)
        print(f"输出张量形状: {output.shape}")
        
        # 验证输出形状
        assert output.shape == x.shape, f"输出形状不匹配: 期望{x.shape}, 实际{output.shape}"
        print("✓ MS_CAM模块测试通过")
        
        return True
        
    except Exception as e:
        print(f"✗ MS_CAM模块测试失败: {e}")
        return False

def test_attention_module():
    """测试AttentionModule类"""
    print("\n=== 测试AttentionModule类 ===")
    
    try:
        # 导入修改后的segformer_head
        from mmseg.models.decode_heads.segformer_head import AttentionModule
        
        # 测试参数
        batch_size = 2
        channels = 768
        height, width = 32, 32
        num_classes = 2
        
        # 创建测试输入
        x = torch.randn(batch_size, channels, height, width)
        print(f"输入张量形状: {x.shape}")
        
        # 创建AttentionModule
        attention_module = AttentionModule(dim=channels, num_classes=num_classes)
        
        # 前向传播
        output = attention_module(x)
        print(f"输出张量形状: {output.shape}")
        
        # 验证输出形状
        assert output.shape == x.shape, f"输出形状不匹配: 期望{x.shape}, 实际{output.shape}"
        print("✓ AttentionModule测试通过")
        
        return True
        
    except Exception as e:
        print(f"✗ AttentionModule测试失败: {e}")
        return False

def test_segformer_head():
    """测试SegFormerHead的集成"""
    print("\n=== 测试SegFormerHead集成 ===")
    
    try:
        from mmseg.models.decode_heads.segformer_head import SegFormerHead
        
        # 模拟SegFormerHead的初始化参数
        feature_strides = [4, 8, 16, 32]
        in_channels = [64, 128, 320, 512]  # 典型的backbone输出通道
        num_classes = 2
        
        # 创建SegFormerHead
        head = SegFormerHead(
            feature_strides=feature_strides,
            in_channels=in_channels,
            num_classes=num_classes,
            decoder_params={'embed_dim': 768}
        )
        
        print("✓ SegFormerHead初始化成功")
        
        # 测试前向传播
        batch_size = 1
        inputs = [
            torch.randn(batch_size, 64, 64, 64),   # c1: 1/4
            torch.randn(batch_size, 128, 32, 32),  # c2: 1/8
            torch.randn(batch_size, 320, 16, 16),  # c3: 1/16
            torch.randn(batch_size, 512, 8, 8)     # c4: 1/32
        ]
        
        output = head(inputs)
        print(f"SegFormerHead输出形状: {output.shape}")
        
        # 验证输出形状
        expected_shape = (batch_size, num_classes, 64, 64)
        assert output.shape == expected_shape, f"输出形状不匹配: 期望{expected_shape}, 实际{output.shape}"
        print("✓ SegFormerHead前向传播测试通过")
        
        return True
        
    except Exception as e:
        print(f"✗ SegFormerHead测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("开始测试MS_CAM模块集成...")
    
    # 运行所有测试
    tests = [
        test_ms_cam_module,
        test_attention_module,
        test_segformer_head
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n=== 测试结果 ===")
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 所有测试通过！MS_CAM模块已成功集成到SegFormer中。")
    else:
        print("❌ 部分测试失败，请检查错误信息。")

if __name__ == "__main__":
    main()
