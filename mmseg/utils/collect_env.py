import os.path as osp
import subprocess
import sys
from collections import defaultdict

import cv2
import mmcv
import torch
import torchvision

try:
    # 尝试从mmcv.utils导入get_git_hash
    from mmcv.utils import get_git_hash
except ImportError:
    # 如果导入失败，定义一个替代函数
    def get_git_hash(path=None, length=7):
        """获取git hash值的替代函数。"""
        try:
            if path is not None:
                cwd = osp.abspath(path)
            else:
                cwd = None
            git_hash = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=cwd).decode().strip()
            if length is not None:
                git_hash = git_hash[:length]
            return git_hash
        except (subprocess.SubprocessError, OSError):
            return 'unknown'

def collect_env():
    """收集环境信息。"""
    env_info = {}
    env_info['sys.platform'] = sys.platform
    env_info['Python'] = sys.version.replace('\n', '')

    cuda_available = torch.cuda.is_available()
    env_info['CUDA available'] = cuda_available

    if cuda_available:
        from torch.utils.cpp_extension import CUDA_HOME
        env_info['CUDA_HOME'] = CUDA_HOME

        if CUDA_HOME is not None and osp.isdir(CUDA_HOME):
            try:
                nvcc = osp.join(CUDA_HOME, 'bin/nvcc')
                nvcc = subprocess.check_output(
                    f'"{nvcc}" -V | tail -n1', shell=True)
                nvcc = nvcc.decode('utf-8').strip()
            except subprocess.SubprocessError:
                nvcc = 'Not Available'
            env_info['NVCC'] = nvcc

        devices = defaultdict(list)
        for k in range(torch.cuda.device_count()):
            devices[torch.cuda.get_device_name(k)].append(str(k))
        for name, devids in devices.items():
            env_info['GPU ' + ','.join(devids)] = name

    # 获取GCC版本
    try:
        gcc = subprocess.check_output('gcc --version | head -n1', shell=True)
        gcc = gcc.decode('utf-8').strip()
        env_info['GCC'] = gcc
    except subprocess.CalledProcessError:
        env_info['GCC'] = 'n/a'

    # 获取PyTorch版本
    env_info['PyTorch'] = torch.__version__
    env_info['PyTorch compiling details'] = torch.__config__.show()

    # 获取TorchVision版本
    env_info['TorchVision'] = torchvision.__version__

    # 获取OpenCV版本
    env_info['OpenCV'] = cv2.__version__

    # 获取MMCV版本
    try:
        from mmcv import __version__ as mmcv_version
        env_info['MMCV'] = mmcv_version
        
        # 尝试获取MMCV编译器信息
        try:
            from mmcv.ops import get_compiler_version, get_compiling_cuda_version
            env_info['MMCV Compiler'] = get_compiler_version()
            env_info['MMCV CUDA Compiler'] = get_compiling_cuda_version()
        except ImportError:
            # 在MMCV 2.0中可能已经移动或移除了这些函数
            env_info['MMCV Compiler'] = 'n/a'
            env_info['MMCV CUDA Compiler'] = 'n/a'
    except ImportError:
        env_info['MMCV'] = 'n/a'
    
    # 获取MMEngine版本
    try:
        from mmengine import __version__ as mmengine_version
        env_info['MMEngine'] = mmengine_version
    except ImportError:
        env_info['MMEngine'] = 'n/a'

    return env_info


if __name__ == '__main__':
    for name, val in collect_env().items():
        print(f'{name}: {val}')
