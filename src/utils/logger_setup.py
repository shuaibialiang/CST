# src/utils/logger_setup.py

import logging
import sys
from datetime import datetime
from pathlib import Path

def setup_logger(logs_dir=Path("logs")):
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取根 logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 清除旧的 handlers 防止重复打印
    if logger.hasHandlers():
        logger.handlers.clear()

    # --- 关键修改点：格式化字符串 ---
    # %(threadName)-10s : 线程名，左对齐，固定占10格
    # %(levelname)-7s   : 日志级别，左对齐，固定占7格
    log_format = logging.Formatter(
        fmt='%(asctime)s | %(threadName)-12s | %(levelname)-7s | %(message)s',
        datefmt='%H:%M:%S'  # 时间只显示时分秒，更清爽
    )

    # 1. 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)

    # 2. 文件输出 (所有日志)
    file_handler = logging.FileHandler(logs_dir / "simulation_main.log", encoding='utf-8')
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)
    
    # 3. 错误单独输出 (可选，方便只看报错)
    err_handler = logging.FileHandler(logs_dir / "simulation_errors.log", encoding='utf-8')
    err_handler.setLevel(logging.ERROR)
    err_handler.setFormatter(log_format)
    logger.addHandler(err_handler)

    return logger