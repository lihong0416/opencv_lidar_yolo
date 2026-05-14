from datetime import datetime
from queue import Queue, Empty
import threading
import time
from typing import Any, Callable, Optional
from rtg_common_package.loggers.logger_utils import create_global_logger
import cv2
from algorithms_package.algl_utils.config_util import get_algl_config
from rtg_common_package.base.camera_base import FrameStruct
from rtg_common_package.base.sub_node_base import DeviceSubNodeBase
from rtg_dao_package.entity import AlgorithmServiceConfig

from py_common_package.system.freq_controller import FreqController


class AlgorithmServiceNodeWithNoDevice(DeviceSubNodeBase):
    def __init__(self, algorithm_service_config: AlgorithmServiceConfig):
        print("AlgorithmServiceNodeWithNoDevice init")
        self.config: AlgorithmServiceConfig = algorithm_service_config
        # device_list: List[DeviceConfig] = [
        #     device for device in algorithm_service_config.device_list if device.enabled
        # ]
        device_list = []
        super().__init__(algorithm_service_config.name, device_list)
        self.ALGL_CONFIG = get_algl_config()
        self.logger = create_global_logger(
            log_format=self.ALGL_CONFIG.LOG_FORMAT,
            log_level=self.ALGL_CONFIG.LOG_LEVEL,
            log_sink=self.ALGL_CONFIG.LOG_SINK,
            log_rotation=self.ALGL_CONFIG.LOG_ROTATION,
            log_retention=self.ALGL_CONFIG.LOG_RETENTION,
        )


class CameraFrameEmulator:
    """
    类装饰器（作为方法装饰器使用）——在实例绑定时启动后台线程从本地视频读取帧并定时回调被装饰的方法。

    :param interval: 帧处理间隔（秒），为 None 时按视频原帧率处理。
    :param camera_id: 传递给回调的相机 id（整型或其它标识）。
    :param video_source: OpenCV 支持的视频源（0=本地摄像头，或本地文件路径/网络流地址）。

    被装饰的方法签名应为: def foo(self, frame: FrameStruct | None, camera_id: int)
    当视频结束时会用 frame=None 回调一次以通知结束（与 mixin 实现兼容）。
    """

    def __init__(self, cls):
        self.cls = cls
        self.workers = {}
        print("CameraFrameEmulator initialized, id:", str(id))

    def __call__(self, *args: Any, **kwds: Any) -> Any:
        # === 递归替换指定父类 ===
        def recursively_replace_base(cls):
            # 防止重复处理标记
            if getattr(cls, "_no_device_replaced", False):
                return
            new_bases = []
            modified = False
            for base in cls.__bases__:
                base_name = base.__name__
                if base_name in ("AlgorithmServiceNodeWithExceptionReporter", "AlgorithmServiceNodeBase"):
                    new_bases.append(AlgorithmServiceNodeWithNoDevice)
                    modified = True
                else:
                    recursively_replace_base(base)
                    new_bases.append(base)
            if modified:
                cls.__bases__ = tuple(new_bases)
                cls._no_device_replaced = True  # 标记已处理

        recursively_replace_base(self.cls)

        # 定义相机模拟Worker回调方法
        def frame_callback(self, frame: FrameStruct | None, camera_id: int):
            self._camera_device_callback(frame, camera_id)
            # print("frame_callback frame:" + str(frame))

        # 修改类的 __init__ 方法
        original_init = self.cls.__init__

        def __new_init__(self, *args, **kwds):
            # TODO 屏蔽原始相机初始化方法
            original_init(self, *args, **kwds)

        self.cls.__init__ = __new_init__

        # 修改类的 destroy_node 方法
        original_destroy_node = self.cls.destroy_node

        def __new_destroy_node(self):
            # 在销毁节点时停止模拟器
            try:
                if self.camera_emulator:
                    self.camera_emulator.stop()
                original_destroy_node(self)
            except Exception:
                pass

        self.cls.destroy_node = __new_destroy_node

        instance = self.cls(*args, **kwds)
        instance_id = id(instance)
        worker = self.workers.get(instance_id)
        if worker is None:
            worker = CameraEmulatorWorker(instance=instance, method=frame_callback)
            self.workers[instance_id] = worker

            instance.camera_emulator = worker

        return instance


class CameraEmulatorWorker:
    """实例化后负责启动两个线程：读取线程与处理线程。"""

    def __init__(self, instance: Any, method: Callable) -> None:
        self.instance = instance
        self.method = method

        self.queue_maxsize = 1
        self.queue_group = {}
        self._running = threading.Event()
        self._reader_threads: list[threading.Thread] = []
        self._processor_thread: Optional[threading.Thread] = None
        self._caps: list[cv2.VideoCapture] = []

    def start(self, interval: Optional[float], camera_id: int, video_source: Any, delay: float = 0.0) -> None:
        # 启动线程
        self.queue_group[camera_id] = Queue(maxsize=self.queue_maxsize)

        # 可选延时启动
        time.sleep(delay)

        if not self._running.is_set():
            self._running.set()

        _reader_thread = threading.Thread(target=self._read_loop, args=(interval, camera_id, video_source), daemon=True)

        _reader_thread.start()
        self._reader_threads.append(_reader_thread)

        if self._processor_thread is None or not self._processor_thread.is_alive():
            self._processor_thread = threading.Thread(target=self._process_loop, daemon=True)
            self._processor_thread.start()

    def stop(self) -> None:
        # 停止线程
        self._running.clear()

        for _reader_thread in self._reader_threads:
            if _reader_thread and _reader_thread.is_alive():
                _reader_thread.join(timeout=2)
        if self._processor_thread and self._processor_thread.is_alive():
            self._processor_thread.join(timeout=2)

        for _cap in self._caps:
            try:
                _cap.release()
            except Exception:
                pass

    def _read_loop(self, interval, camera_id: int, video_source: Any) -> None:
        """持续读取视频帧并放入队列。"""
        try:
            _cap = cv2.VideoCapture(video_source)
            self._caps.append(_cap)

            frame_queue = self.queue_group[camera_id]

            # 仅在未指定间隔时使用视频帧率
            fps = _cap.get(cv2.CAP_PROP_FPS) or 0.0
            if interval is None and fps > 0.0:
                interval = 1.0 / fps
            elif interval is None:
                interval = 1.0

            fc = FreqController(interval)

            while self._running.is_set() and _cap.isOpened():
                fc.update()

                ret, frame = _cap.read()
                if not ret:
                    print(f"CameraEmulatorWorker{camera_id} video ended, sending None frame")
                    break

                # 若队列已满，丢弃最旧的一帧以保持实时性
                try:
                    try:
                        frame_queue.get_nowait()
                        # print("CameraEmulatorWorker frame queue full, dropping oldest frame")
                    except Exception:
                        pass
                    frame_struct = FrameStruct(frame=frame, timestamp=datetime.now())
                    frame_queue.put((frame_struct, camera_id), timeout=0.1)
                except Exception:
                    pass

        except Exception as e:
            pass

    def _process_loop(self) -> None:
        """从队列取帧并按间隔回调被装饰方法。"""
        fc = FreqController(0.04)
        while self._running.is_set():
            fc.update()
            try:
                for frame_queue in self.queue_group.values():
                    (frame_struct, camera_id) = frame_queue.get_nowait()

                    try:
                        self.method(self.instance, frame_struct, camera_id)
                    except Exception:
                        pass
            except Empty:
                pass
