import sys
from pathlib import Path
from loguru import logger
from common.config import settings


def configure_logging():
    """配置日志系统，支持stdout/stderr输出此文件输出，支持大小和时间轮转"""
    # 移除默认的handler
    logger.remove()

    # 获取日志级别
    try:
        log_level = settings.log_level.upper()
    except (AttributeError, ValueError):
        log_level = "INFO"

    if settings.log_output_type == "file":
        # 文件日志配置
        log_file_path = Path(settings.log_file_path)

        # 确保日志目录存在
        log_file_path.parent.mkdir(parents=True, exist_ok=True)

        # 日志文件轮转配置
        rotation_size = f"{settings.log_file_max_size}MB"
        backup_count = settings.log_file_backup_count

        # 配置文件处理器 - 支持按大小轮转，时间轮转通过crontab或其他方式处理
        logger.add(
            str(log_file_path),
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
            rotation=rotation_size,  # 按大小轮转
            retention=backup_count,  # 保留的日志文件数
            compression="zip",  # 压缩旧日志文件
            enqueue=True,  # 异步写入，提高性能
            backtrace=True,
            diagnose=True,
        )
    else:
        # 控制台输出 (适配容器环境)
        logger.add(
            sys.stdout,
            level=log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            colorize=True,
            backtrace=True,
            diagnose=True,
        )

    logger.info(
        f"Logging configured: output_type={settings.log_output_type}, level={log_level}"
    )


# 初始化全局配置
configure_logging()
