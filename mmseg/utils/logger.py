import logging

# Try to import from mmcv first (for backward compatibility)
try:
    from mmcv.utils import get_logger
except ImportError:
    # Fall back to mmengine if mmcv.utils.get_logger is not available
    try:
        from mmengine.logging import get_logger
    except ImportError:
        # Define our own get_logger function if neither is available
        def get_logger(name, log_file=None, log_level=logging.INFO):
            """Get root logger.
            
            Args:
                name (str): Logger name.
                log_file (str | None): The log filename. If specified, a FileHandler
                    will be added to the logger.
                log_level (int): The logger level.
            
            Returns:
                logging.Logger: The obtained logger.
            """
            logger = logging.getLogger(name)
            
            if logger.hasHandlers():
                return logger
                
            format_str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            logging.basicConfig(format=format_str, level=log_level)
            
            if log_file is not None:
                file_handler = logging.FileHandler(log_file, 'w')
                file_handler.setFormatter(logging.Formatter(format_str))
                file_handler.setLevel(log_level)
                logger.addHandler(file_handler)
                
            return logger

def get_root_logger(log_file=None, log_level=logging.INFO):


    logger = get_logger(name='mmseg', log_file=log_file, log_level=log_level)

    return logger

def print_log(msg, logger=None, level=logging.INFO):
    """Print a log message.
    
    Args:
        msg (str): The message to be logged.
        logger (logging.Logger | str | None): The logger to be used.
            Some special loggers are:
            - "silent": no message will be printed.
            - other str: the logger obtained with `get_logger(logger)`.
            - None: The `print()` method will be used to print log messages.
        level (int): Logging level. Only available when `logger` is a Logger
            object or "root".
    """
    if logger is None:
        print(msg)
    elif isinstance(logger, logging.Logger):
        logger.log(level, msg)
    elif logger == 'silent':
        pass
    elif isinstance(logger, str):
        _logger = get_logger(logger)
        _logger.log(level, msg)
    else:
        raise TypeError(
            'logger should be either a logging.Logger object, str, '
            f'"silent" or None, but got {type(logger)}')