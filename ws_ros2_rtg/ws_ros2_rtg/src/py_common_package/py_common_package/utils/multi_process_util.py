from multiprocessing import Queue
from queue import Empty, Full
from typing import Any


def put_queue_data(q: Queue, data, max_retries=1) -> None:
    for _ in range(max_retries + 1):
        try:
            q.put(obj=data, block=False)
            return
        except Full:
            try:
                q.get(block=False)
            except:
                pass


def get_queue_data(q: Queue):
    try:
        return q.get(block=False)
    except Empty:
        return None


def init_multiprocess_logger(log_sink, log_format, log_level, log_rotation=None, log_retention=None):
    """
    初始化多进程安全的 loguru logger
    
    解决多进程日志轮转问题：
    - 使用文件锁确保多进程安全写入
    - 基于文件创建时间（birth time）判断轮转
    - 支持时间格式（如 "00:00"）和时长格式（如 "20 seconds", "1 day"）
    - 确保所有进程写入同一个日志文件，轮转后也不会创建多个文件
    - birthtime 只获取一次并缓存，仅当 inode 变化时重新获取
    
    Args:
        log_sink: 日志文件路径
        log_format: 日志格式
        log_level: 日志级别
        log_rotation: 轮转配置，如 "00:00"（每天指定时间）, "20 seconds", "1 day" 等。默认为 "00:00"
        log_retention: 日志保留配置
    
    Returns:
        配置好的 loguru logger
    """
    import loguru
    import sys
    import os
    import fcntl
    import time
    from datetime import datetime
    import re
    
    logger = loguru.logger
    logger.remove()
    
    # 如果没有配置轮转，默认使用 "00:00"（每天轮转）
    if not log_rotation:
        log_rotation = "00:00"
    
    # 确保日志文件路径是绝对路径
    log_sink_abs = os.path.abspath(log_sink)
    
    # 确保日志目录存在
    log_dir = os.path.dirname(log_sink_abs)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    
    # 控制台输出
    logger.add(
        sink=sys.stderr,
        format=log_format,
        level=log_level,
        colorize=True,
        enqueue=True,
    )
    
    # 解析轮转配置
    rotation_type = None  # 'time' 或 'duration'
    rotation_time = None  # 时间格式，如 (0, 0) 表示 00:00
    rotation_seconds = None  # 时长格式，秒数
    
    if isinstance(log_rotation, str):
        # 检查是否是时间格式 "HH:MM"
        if ":" in log_rotation:
            try:
                hour, minute = map(int, log_rotation.split(":"))
                if 0 <= hour < 24 and 0 <= minute < 60:
                    rotation_type = 'time'
                    rotation_time = (hour, minute)
            except Exception:
                pass
        
        # 如果不是时间格式，尝试解析时长格式
        if rotation_type is None:
            match = re.match(r'(\d+)\s*(second|minute|hour|day)s?', log_rotation.lower())
            if match:
                value, unit = match.groups()
                value = int(value)
                rotation_type = 'duration'
                if unit.startswith('second'):
                    rotation_seconds = value
                elif unit.startswith('minute'):
                    rotation_seconds = value * 60
                elif unit.startswith('hour'):
                    rotation_seconds = value * 3600
                elif unit.startswith('day'):
                    rotation_seconds = value * 86400
    
    # ====== 缓存：birthtime 只取一次，inode 变化时重新获取 ======
    cache: dict[str, float | int | None] = {
        'cached_birthtime': None,  # 缓存的文件创建时间
        'cached_inode': None,      # 缓存的文件 inode
    }
    
    def get_file_inode():
        """快速获取文件的 inode"""
        try:
            return os.stat(log_sink_abs).st_ino
        except Exception:
            return None
    
    def get_file_birthtime():
        """使用 stat 命令获取文件的创建时间（birth time）"""
        if not os.path.exists(log_sink_abs):
            return None
        
        try:
            import subprocess
            result = subprocess.run(
                ['stat', '-c', '%W', log_sink_abs],
                capture_output=True,
                text=True,
                timeout=1
            )
            if result.returncode == 0 and result.stdout.strip():
                birthtime_str = result.stdout.strip()
                if birthtime_str != '0':
                    return float(birthtime_str)
        except Exception:
            pass
        return None
    
    def get_cached_birthtime():
        """获取缓存的 birthtime，仅当 inode 变化时重新获取"""
        current_inode = get_file_inode()
        
        # 文件不存在
        if current_inode is None:
            cache['cached_inode'] = None
            cache['cached_birthtime'] = None
            return None
        
        # inode 变化，重新获取 birthtime
        if current_inode != cache['cached_inode']:
            cache['cached_inode'] = current_inode
            cache['cached_birthtime'] = get_file_birthtime()
        
        return cache['cached_birthtime']
    
    def should_rotate_by_time(file_birthtime, current_time):
        """判断是否应该基于时间格式轮转（如 00:00）"""
        if not file_birthtime or rotation_type != 'time' or rotation_time is None:
            return False
        
        birth_datetime = datetime.fromtimestamp(file_birthtime)
        birth_date = birth_datetime.date()
        current_datetime = datetime.fromtimestamp(current_time)
        current_date = current_datetime.date()
        
        today_rotation = datetime.combine(current_date, datetime.min.time().replace(
            hour=rotation_time[0], minute=rotation_time[1], second=0
        ))
        
        if current_datetime >= today_rotation:
            if birth_date < current_date:
                return True
            elif birth_date == current_date and file_birthtime < today_rotation.timestamp():
                return True
        
        return False
    
    def should_rotate(file_birthtime, current_time):
        """判断是否需要轮转"""
        if not file_birthtime:
            return False
        
        if rotation_type == 'time':
            return should_rotate_by_time(file_birthtime, current_time)
        elif rotation_type == 'duration' and rotation_seconds:
            return (current_time - file_birthtime) >= rotation_seconds
        
        return False
    
    def locked_file_sink(message):
        """带文件锁的文件 sink"""
        try:
            current_time = time.time()
            
            # 使用缓存获取 birthtime（不会每次都调用 stat 命令）
            file_birthtime = get_cached_birthtime()
            need_rotation = should_rotate(file_birthtime, current_time)
            
            # 对日志文件加锁
            with open(log_sink_abs, 'a', encoding='utf-8') as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    if need_rotation and os.path.exists(log_sink_abs):
                        # 在锁内再次检查 inode 和 birthtime
                        current_inode = get_file_inode()
                        if current_inode == cache['cached_inode']:
                            # 在锁内重新获取 birthtime 确保准确
                            file_birthtime = get_file_birthtime()
                            if file_birthtime and should_rotate(file_birthtime, current_time):
                                # 执行轮转
                                rotation_suffix = datetime.fromtimestamp(file_birthtime).strftime("%Y-%m-%d_%H-%M-%S")
                                rotated_file = f"{log_sink_abs}.{rotation_suffix}"
                                counter = 1
                                while os.path.exists(rotated_file):
                                    rotated_file = f"{log_sink_abs}.{rotation_suffix}_{counter}"
                                    counter += 1
                                try:
                                    os.rename(log_sink_abs, rotated_file)
                                    # 轮转成功后清空缓存
                                    cache['cached_inode'] = None
                                    cache['cached_birthtime'] = None
                                except Exception:
                                    pass
                        else:
                            # inode 变化，更新缓存
                            cache['cached_inode'] = current_inode
                            cache['cached_birthtime'] = None
                    
                    f.write(message)
                    f.flush()
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception as e:
            sys.stderr.write(f"日志写入失败: {e}\n")
            sys.stderr.write(message)
    
    logger.add(
        sink=locked_file_sink,
        format=log_format,
        level=log_level,
        enqueue=False,
        serialize=False,
        backtrace=True,
        diagnose=True,
    )
    
    return logger
