#!/usr/bin/env python3
"""
调试导入问题
"""

import sys
import os

def debug_import():
    """调试导入问题"""
    print("=== 调试导入问题 ===")
    
    # 检查文件是否存在
    ms_cam_file = "MS_CAM.py"
    if os.path.exists(ms_cam_file):
        print(f"✅ {ms_cam_file} 文件存在")
        
        # 读取文件内容
        with open(ms_cam_file, 'r', encoding='utf-8') as f:
            content = f.read()
            print(f"文件大小: {len(content)} 字符")
            
            # 检查是否包含MS_CAM类定义
            if "class MS_CAM" in content:
                print("✅ 文件中包含MS_CAM类定义")
            else:
                print("❌ 文件中不包含MS_CAM类定义")
                
            # 检查文件末尾
            lines = content.split('\n')
            print(f"文件总行数: {len(lines)}")
            print("文件最后几行:")
            for i, line in enumerate(lines[-5:], len(lines)-4):
                print(f"{i}: {line}")
    else:
        print(f"❌ {ms_cam_file} 文件不存在")
    
    # 尝试直接导入模块
    try:
        import MS_CAM
        print("✅ MS_CAM模块导入成功")
        print(f"模块属性: {dir(MS_CAM)}")
        
        # 检查是否有MS_CAM类
        if hasattr(MS_CAM, 'MS_CAM'):
            print("✅ 模块中包含MS_CAM类")
        else:
            print("❌ 模块中不包含MS_CAM类")
            
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_import()
