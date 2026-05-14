from loguru import logger
from loguru._logger import Logger as _Logger
import sys
from pathlib import Path

from regex import T
from sympy import false


def create_algl_default_logger_sink(name: str, node_name: str) -> str:
    """
    创建算法节点默认日志文件路径。

    参数:
        name: 日志文件名
        node_name: 节点名称

    返回:
        默认日志文件完整路径字符串
    """
    return f"./node_logs/{node_name}/{name}.log"

def create_global_logger(
    log_format: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | <cyan>{message}</cyan>",
    log_level: str = "INFO",
    log_sink: str | Path = "./node_logs/algl.log",
    log_rotation: str | int = "10 MB",
    log_retention: str | int = "7 days",
    enable_stderr: bool = True,
    colorize: bool = True,
) -> _Logger:
    """
    创建全局 loguru 日志器，可配置输出格式与文件策略。

    参数:
        log_format: 日志格式字符串
        log_level: 日志级别（如 "INFO", "DEBUG"）
        log_sink: 文件路径或其他 sink（例如 sys.stdout）
        log_rotation: 日志文件轮转条件
        log_retention: 日志文件保留策略
        enable_stderr: 是否同时输出到 stderr 控制台
        colorize: 是否启用彩色输出
    """
    logger.remove()

    if enable_stderr:
        logger.add(
            sink=sys.stderr,
            format=log_format,
            level=log_level,
            colorize=colorize,
        )

    # 写入文件 sink
    logger.add(
        sink=log_sink,
        format=log_format,
        rotation=log_rotation,
        retention=log_retention,
        level=log_level,
        colorize=False,
        enqueue=True,  # 多进程安全
        serialize=False,
        backtrace=True,
        diagnose=True,
    )

    return logger


def bind_global_logger(
    module: str,
    log_format: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | <cyan>{message}</cyan>",
    log_level: str = "INFO",
    log_sink: str | Path = "./node_logs/algl.log",
    log_rotation: str | int = "10 MB",
    log_retention: str | int = "7 days",
    colorize: bool = True,
) -> _Logger:
    """
    绑定新的日志器到全局 loguru 日志器，可配置输出格式与文件策略。
    用于子进程日志记录。
    参数:
        log_format: 日志格式字符串
        log_level: 日志级别（如 "INFO", "DEBUG"）
        log_sink: 文件路径或其他 sink（例如 sys.stdout）
        log_rotation: 日志文件轮转条件
        log_retention: 日志文件保留策略
        enable_stderr: 是否同时输出到 stderr 控制台
        colorize: 是否启用彩色输出
    """
    _logger = logger.bind(module=module) # type: ignore

    # 写入文件 sink
    _logger.add(
        sink=log_sink,
        format=log_format,
        rotation=log_rotation,
        retention=log_retention,
        level=log_level,
        colorize=colorize,
        enqueue=True,  # 多进程安全
        serialize=False,
        backtrace=True,
        diagnose=True,
        filter=lambda record: record["extra"].get("module") == module
    )

    return _logger