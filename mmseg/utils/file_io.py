# 创建文件 mmseg/utils/file_io.py
from mmengine.fileio import LocalBackend, FileClient

def create_file_backend(args):
    """创建兼容新旧版本的文件后端"""
    if isinstance(args, dict):
        if 'backend' in args:
            backend_type = args['backend']
            if backend_type == 'disk':
                # 旧版'disk'转为新版'local'
                return LocalBackend()
            else:
                # 其他后端使用FileClient创建
                return FileClient(**args)
    # 默认返回本地后端
    return LocalBackend()