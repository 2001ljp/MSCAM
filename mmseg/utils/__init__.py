from .collect_env import collect_env
from .logger import get_root_logger, print_log

__all__ = ['get_root_logger', 'collect_env', 'print_log']

def register_all_modules(init_default_scope=True):
    """注册所有模块。
    
    Args:
        init_default_scope (bool): 是否初始化默认作用域。默认值为True。
    """
    import mmseg.models
    import mmseg.datasets
    
    # 这两行已经在各自的__init__.py中完成了导入和注册
    # 这里仅作为明确的记录
    
    return
