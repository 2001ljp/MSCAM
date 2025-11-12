#!/usr/bin/env python3
"""
简单的MS_CAM模块测试脚本
验证模块是否能正确导入和运行
"""

import torch
import torch.nn as nn
import sys
import os

def test_ms_cam_import():
    """测试MS_CAM模块导入"""
    print("=== 测试MS_CAM模块导入 ===")
    
    try:
        # 直接导入MS_CAM
        from MS_CAM import MS_CAM
        print("✅ MS_CAM模块导入成功")
        return True
    except ImportError as e:
        print(f"❌ MS_CAM模块导入失败: {e}")
        return False

def test_ms_cam_functionality():
    """测试MS_CAM模块功能"""
    print("\n=== 测试MS_CAM模块功能 ===")
    
    try:
        from MS_CAM import MS_CAM
        
        # 测试参数
        batch_size = 2
        channels = 64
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
        print("✅ MS_CAM模块功能测试通过")
        
        return True
        
    except Exception as e:
        print(f"❌ MS_CAM模块功能测试失败: {e}")
        return False

def test_segformer_integration():
    """测试SegFormer集成"""
    print("\n=== 测试SegFormer集成 ===")
    
    try:
        # 测试导入segformer_head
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
        print("✅ SegFormer集成测试通过")
        
        return True
        
    except Exception as e:
        print(f"❌ SegFormer集成测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("开始测试MS_CAM模块...")
    
    # 运行所有测试
    tests = [
        test_ms_cam_import,
        test_ms_cam_functionality,
        test_segformer_integration
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n=== 测试结果 ===")
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 所有测试通过！MS_CAM模块已成功集成。")
    else:
        print("❌ 部分测试失败，请检查错误信息。")

if __name__ == "__main__":
    main()
