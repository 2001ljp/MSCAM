#!/usr/bin/env python3
"""
测试BEMSSANet模块集成后的模型是否能正常启动
"""

import sys
import os
import torch
import torch.nn as nn
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath('.'))

def test_bemssa_import():
    """测试BEMSSANet模块是否能正常导入"""
    print("=" * 60)
    print("测试1: BEMSSANet模块导入")
    print("=" * 60)
    
    try:
        from correct_lightweight_disease_net import BEMSSANet
        print("✓ BEMSSANet模块导入成功")
        return True
    except ImportError as e:
        print(f"✗ BEMSSANet模块导入失败: {e}")
        return False
    except Exception as e:
        print(f"✗ BEMSSANet模块导入出现其他错误: {e}")
        return False

def test_bemssa_instantiation():
    """测试BEMSSANet模块是否能正常实例化"""
    print("\n" + "=" * 60)
    print("测试2: BEMSSANet模块实例化")
    print("=" * 60)
    
    try:
        from correct_lightweight_disease_net import BEMSSANet
        
        # 测试不同的输入参数
        test_cases = [
            (256, 2),   # 标准配置
            (128, 2),   # 较小通道数
            (512, 3),   # 更多类别
        ]
        
        for input_channels, num_classes in test_cases:
            print(f"测试参数: input_channels={input_channels}, num_classes={num_classes}")
            model = BEMSSANet(input_channels=input_channels, num_classes=num_classes)
            print(f"✓ 实例化成功，参数量: {sum(p.numel() for p in model.parameters()):,}")
            
    except Exception as e:
        print(f"✗ BEMSSANet模块实例化失败: {e}")
        return False
    
    return True

def test_bemssa_forward():
    """测试BEMSSANet模块前向传播"""
    print("\n" + "=" * 60)
    print("测试3: BEMSSANet模块前向传播")
    print("=" * 60)
    
    try:
        from correct_lightweight_disease_net import BEMSSANet
        
        model = BEMSSANet(input_channels=256, num_classes=2)
        model.eval()
        
        # 测试不同尺寸的输入
        test_sizes = [(1, 256, 32, 32), (1, 256, 64, 64), (2, 256, 128, 128)]
        
        for batch_size, channels, height, width in test_sizes:
            print(f"测试输入尺寸: {batch_size}x{channels}x{height}x{width}")
            x = torch.randn(batch_size, channels, height, width)
            
            with torch.no_grad():
                output = model(x)
                print(f"✓ 前向传播成功，输出尺寸: {output.shape}")
                
                # 检查输出是否合理
                assert output.shape == (batch_size, 2, height, width), f"输出尺寸不匹配: {output.shape}"
                assert not torch.isnan(output).any(), "输出包含NaN值"
                assert not torch.isinf(output).any(), "输出包含无穷值"
                
    except Exception as e:
        print(f"✗ BEMSSANet模块前向传播失败: {e}")
        return False
    
    return True

def test_segformer_head_integration():
    """测试SegFormerHead集成BEMSSANet"""
    print("\n" + "=" * 60)
    print("测试4: SegFormerHead集成BEMSSANet")
    print("=" * 60)
    
    try:
        from mmseg.models.decode_heads.segformer_head import SegFormerHead
        
        # 创建SegFormerHead实例
        head = SegFormerHead(
            in_channels=[64, 128, 320, 512],
            in_index=[0, 1, 2, 3],
            feature_strides=[4, 8, 16, 32],
            channels=128,
            dropout_ratio=0.1,
            num_classes=2,
            norm_cfg=dict(type='BN', requires_grad=True),
            align_corners=False,
            decoder_params=dict(embed_dim=256)
        )
        
        print("✓ SegFormerHead实例化成功")
        
        # 测试前向传播
        head.eval()
        
        # 模拟SegFormer的多尺度特征
        inputs = [
            torch.randn(1, 64, 128, 128),   # 1/4 scale
            torch.randn(1, 128, 64, 64),    # 1/8 scale  
            torch.randn(1, 320, 32, 32),    # 1/16 scale
            torch.randn(1, 512, 16, 16),    # 1/32 scale
        ]
        
        with torch.no_grad():
            output = head(inputs)
            print(f"✓ SegFormerHead前向传播成功，输出尺寸: {output.shape}")
            
            # 检查输出
            assert output.shape == (1, 2, 128, 128), f"输出尺寸不匹配: {output.shape}"
            assert not torch.isnan(output).any(), "输出包含NaN值"
            assert not torch.isinf(output).any(), "输出包含无穷值"
            
    except Exception as e:
        print(f"✗ SegFormerHead集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def test_model_parameter_count():
    """测试模型参数量"""
    print("\n" + "=" * 60)
    print("测试5: 模型参数量统计")
    print("=" * 60)
    
    try:
        from correct_lightweight_disease_net import BEMSSANet
        
        model = BEMSSANet(input_channels=256, num_classes=2)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"总参数量: {total_params:,}")
        print(f"可训练参数量: {trainable_params:,}")
        
        # 检查是否在合理范围内（< 300K）
        if total_params < 300000:
            print("✓ 参数量在合理范围内 (< 300K)")
        else:
            print(f"⚠ 参数量超出预期: {total_params:,} (目标 < 300K)")
            
    except Exception as e:
        print(f"✗ 参数量统计失败: {e}")
        return False
    
    return True

def main():
    """主测试函数"""
    print("BEMSSANet模块集成测试")
    print("=" * 60)
    
    tests = [
        test_bemssa_import,
        test_bemssa_instantiation, 
        test_bemssa_forward,
        test_segformer_head_integration,
        test_model_parameter_count
    ]
    
    results = []
    for test_func in tests:
        try:
            result = test_func()
            results.append(result)
        except Exception as e:
            print(f"✗ 测试 {test_func.__name__} 出现异常: {e}")
            results.append(False)
    
    # 总结测试结果
    print("\n" + "=" * 60)
    print("测试结果总结")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"通过测试: {passed}/{total}")
    
    if passed == total:
        print("🎉 所有测试通过！BEMSSANet模块集成成功！")
        return True
    else:
        print("❌ 部分测试失败，请检查错误信息")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
