"""
相机重连队列管理器
为每个相机ID维护一个重连队列，确保同一相机的多个节点依次重连，避免同时重连导致资源竞争
使用文件锁实现跨进程同步
"""
import os
import time
import threading
import fcntl
from pathlib import Path
from typing import Callable, Optional
from py_common_package.meta_class import Singleton


class CameraRetryQueue(metaclass=Singleton):
    """相机重连队列管理器（单例）"""
    
    def __init__(self):
        # 为每个相机ID维护一个锁文件路径和队列状态
        self._lock_dir = Path("/tmp/rtg_camera_retry_locks")
        self._lock_dir.mkdir(exist_ok=True, mode=0o755)
        
        # 线程本地存储，记录当前线程持有的锁
        self._local = threading.local()
        
        # 每个相机ID的重连队列状态（进程内）
        # {camera_id: {'queue': [], 'processing': False, 'lock_file': Path}}
        self._queue_states: dict[int, dict] = {}
        self._queue_lock = threading.Lock()
    
    def _get_lock_file_path(self, camera_id: int) -> Path:
        """获取相机ID对应的锁文件路径"""
        return self._lock_dir / f"camera_{camera_id}.lock"
    
    def _acquire_file_lock(self, camera_id: int, timeout: float = 30.0) -> bool:
        """
        获取文件锁（跨进程同步）
        
        Args:
            camera_id: 相机ID
            timeout: 超时时间（秒）
            
        Returns:
            是否成功获取锁
        """
        lock_file = self._get_lock_file_path(camera_id)
        lock_file.touch(exist_ok=True)
        
        fd = None
        try:
            # 打开锁文件
            fd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT)
            
            start_time = time.time()
            while time.time() - start_time < timeout:
                try:
                    # 尝试获取非阻塞锁
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    # 成功获取锁
                    self._local.lock_fd = fd
                    self._local.camera_id = camera_id
                    return True
                except BlockingIOError:
                    # 锁被占用，等待一小段时间后重试
                    time.sleep(0.1)
            
            # 超时，关闭文件描述符
            if fd is not None:
                os.close(fd)
            return False
        except Exception as e:
            print(f"获取文件锁失败 (Camera{camera_id}): {e}")
            if fd is not None:
                try:
                    os.close(fd)
                except:
                    pass
            return False
    
    def _release_file_lock(self):
        """释放文件锁"""
        if hasattr(self._local, 'lock_fd'):
            try:
                fcntl.flock(self._local.lock_fd, fcntl.LOCK_UN)
                os.close(self._local.lock_fd)
                self._local.lock_fd = None
                self._local.camera_id = None
            except Exception as e:
                print(f"释放文件锁失败: {e}")
    
    def enqueue_retry(self, camera_id: int, retry_func: Callable[[], None], timeout: float = 30.0) -> bool:
        """
        将重连任务加入队列，等待轮到该节点时执行
        
        Args:
            camera_id: 相机ID
            retry_func: 重连函数（无参数，无返回值）
            timeout: 等待超时时间（秒）
            
        Returns:
            是否成功执行重连
        """
        print(f"Camera{camera_id} 请求加入重连队列...")
        
        # 尝试获取文件锁（跨进程同步）
        if not self._acquire_file_lock(camera_id, timeout=timeout):
            print(f"Camera{camera_id} 获取重连锁超时，可能其他节点正在重连")
            return False
        
        try:
            print(f"Camera{camera_id} 获取到重连锁，开始执行重连...")
            # 执行重连
            retry_func()
            print(f"Camera{camera_id} 重连完成，释放锁")
            return True
        except Exception as e:
            print(f"Camera{camera_id} 重连执行异常: {e}")
            return False
        finally:
            # 释放文件锁
            self._release_file_lock()
    
    def cleanup(self, camera_id: Optional[int] = None):
        """
        清理锁文件
        
        Args:
            camera_id: 如果指定，只清理该相机的锁文件；否则清理所有
        """
        if camera_id is not None:
            lock_file = self._get_lock_file_path(camera_id)
            if lock_file.exists():
                try:
                    lock_file.unlink()
                except:
                    pass
        else:
            # 清理所有锁文件
            for lock_file in self._lock_dir.glob("camera_*.lock"):
                try:
                    lock_file.unlink()
                except:
                    pass
