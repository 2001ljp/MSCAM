#!/usr/bin/env python3
"""
直接测试MS_CAM模块
"""

import torch
import torch.nn as nn

def test_ms_cam_direct():
    """直接测试MS_CAM模块"""
    print("=== 直接测试MS_CAM模块 ===")
    
    try:
        # 直接导入MS_CAM类
        from MS_CAM import MS_CAM
        print("✅ MS_CAM类导入成功")
        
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
        
        print(f"MS_CAM模块参数数量: {sum(p.numel() for p in ms_cam.parameters())}")
        
        # 前向传播
        output = ms_cam(x)
        print(f"输出张量形状: {output.shape}")
        
        # 验证输出形状
        assert output.shape == x.shape, f"输出形状不匹配: 期望{x.shape}, 实际{output.shape}"
        print("✅ MS_CAM模块功能测试通过")
        
        return True
        
    except Exception as e:
        print(f"❌ MS_CAM模块测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_ms_cam_direct()
