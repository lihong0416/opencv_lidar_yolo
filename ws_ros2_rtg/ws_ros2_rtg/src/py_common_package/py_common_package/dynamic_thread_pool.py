import threading
import queue
import time
from concurrent.futures import Future
from typing import Callable, Optional




class CustomDynamicThreadPool:
    """
    自退出型线程池（带 Future 返回值）
        支持按需启动线程
        队列满时可配置：阻塞等待 或 直接丢弃
        提供 on_block 回调，可感知进入阻塞或丢弃时机
        空闲线程自动退出，轻量高效
    """

    def __init__(
        self,
        max_threads=16,
        max_queue=64,
        idle_timeout=0.5,
        drop_when_full: bool = False,  # True → 丢弃任务, False → 阻塞等待
        default_callback: Optional[Callable[[Future], None]] = None,
        on_block: Optional[Callable[[float, bool, str], None]] = None,  # (wait_time, dropped)
    ):
        self.max_threads = max_threads
        self.idle_timeout = idle_timeout
        self.tasks = queue.Queue(maxsize=max_queue)
        self.active_threads = 0
        self._stop = False
        self._lock = threading.Lock()
        self.default_callback = default_callback or self._default_task_callback
        self.on_block = on_block or self._default_block_callback
        self.drop_when_full = drop_when_full


    def _worker(self):
        """线程主循环：持续取任务执行，到空闲超时退出"""
        while True:
            try:
                func, args, kwargs, future = self.tasks.get(timeout=self.idle_timeout)
            except queue.Empty:
                break

            try:
                if self._stop:
                    future.cancel()
                    continue

                if future.set_running_or_notify_cancel():
                    try:
                        result = func(*args, **kwargs)
                    except Exception as e:
                        future.set_exception(e)
                    else:
                        future.set_result(result)
            finally:
                self.tasks.task_done()

        with self._lock:
            self.active_threads -= 1

    def submit(self, fn, *args, **kwargs):
        """提交任务，支持阻塞或丢弃行为，并触发 on_block 回调"""
        if self._stop:
            raise RuntimeError("CustomThreadPool already shutdown")

        future = Future()
        future.add_done_callback(self.default_callback)

        start_wait = time.time()

        if not self.drop_when_full:
            # 阻塞等待模式
            while True:
                if self._stop:
                    future.cancel()
                    return future
                try:
                    self.tasks.put((fn, args, kwargs, future), timeout=0.1)
                    break
                except queue.Full:
                    if self.on_block:
                        # dropped=False 表示还在等待
                        self.on_block(time.time() - start_wait, False, getattr(fn, "__name__", str(fn)))
        else:
            # 丢弃模式
            try:
                self.tasks.put_nowait((fn, args, kwargs, future))
            except queue.Full:
                if self.on_block:
                    # dropped=True 表示此任务被丢弃
                    self.on_block(0.0, True, getattr(fn, "__name__", str(fn)))
                future.cancel()
                return future

        with self._lock:
            if self.active_threads < self.max_threads:
                self.active_threads += 1
                threading.Thread(target=self._worker, daemon=True).start()

        return future

    def shutdown(self, wait=True):
        """关闭线程池"""
        self._stop = True
        if wait:
            self.tasks.join()
            while True:
                with self._lock:
                    if self.active_threads == 0:
                        break
                time.sleep(0.05)


    # 默认任务回调
    def _default_task_callback(self, fut: Future):
        if fut.cancelled():
            return
        if (exc := fut.exception()) is not None:
            print(f"[CustomThreadPool] 任务异常: {exc!r}")

    # 阻塞或丢弃时的默认回调
    def _default_block_callback(self, wait_time: float, dropped: bool, func_name: str):
        if dropped:
            print(f"[CustomThreadPool] 队列已满，任务被丢弃 (函数={func_name})")
        else:
            print(f"[CustomThreadPool] 队列繁忙，已等待 {wait_time:.2f}s (函数={func_name})")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown(wait=True)