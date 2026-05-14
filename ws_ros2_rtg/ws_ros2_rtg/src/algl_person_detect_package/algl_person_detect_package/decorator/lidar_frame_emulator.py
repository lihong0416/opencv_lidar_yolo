from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
import threading
import time
from typing import Any, Callable, Iterator, Optional

import numpy as np
from numpy.lib.npyio import NpzFile
import open3d as o3d
from algorithms_package.algl_utils.config_util import get_algl_config
from py_common_package.system.freq_controller import FreqController
from rtg_common_package.base.sub_node_base import DeviceSubNodeBase, AlgorithmServiceNodeWithExceptionReporter
from rtg_common_package.loggers.logger_utils import create_global_logger
from rtg_dao_package.entity import AlgorithmServiceConfig
from rtg_common_package.base.unified_inference_client_base import UnifiedInferenceClientBase
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header
import sensor_msgs_py.point_cloud2 as pc2


class UnifiedInferenceClientBaseWithNoDevice(UnifiedInferenceClientBase):
	def __init__(self, algorithm_service_config: AlgorithmServiceConfig):
		print("UnifiedInferenceClientBaseWithNoDevice init")
		algorithm_service_config.device_list = []
		super().__init__(algorithm_service_config)
		self.ALGL_CONFIG = get_algl_config()
		self.logger = create_global_logger(
			log_format=self.ALGL_CONFIG.LOG_FORMAT,
			log_level=self.ALGL_CONFIG.LOG_LEVEL,
			log_sink=self.ALGL_CONFIG.LOG_SINK,
			log_rotation=self.ALGL_CONFIG.LOG_ROTATION,
			log_retention=self.ALGL_CONFIG.LOG_RETENTION,
		)


class LidarFrameEmulator:
	"""
	雷达模拟器装饰器。

	被装饰类实例化后会挂载 ``lidar_emulator``，通过 ``start`` 启动模拟播放：
	- 支持输入单个文件、目录、或文件列表
	- 支持 ``.pcd`` /``.pcd2`` / ``.npy`` / ``.npz``
	- 支持播放一次或循环播放

	被回调方法签名为: ``def _lidar_callback(self, msg: PointCloud2, lidar_id: int)``
	"""

	def __init__(self, cls):
		self.cls = cls
		self.workers: dict[int, LidarEmulatorWorker] = {}
		print("LidarFrameEmulator initialized")

	def __call__(self, *args: Any, **kwds: Any) -> Any:
		def replace_direct_bases(cls):
			if getattr(cls, "_no_device_replaced", False):
				return

			replacement = UnifiedInferenceClientBaseWithNoDevice
			target_names = ("AlgorithmServiceNodeWithExceptionReporter", "AlgorithmServiceNodeBase")
			new_bases = []
			modified = False

			for base in cls.__bases__:
				if base.__name__ in target_names:
					# 避免替换后形成继承环
					if issubclass(replacement, base) or issubclass(base, replacement):
						new_bases.append(base)
						continue
					new_bases.append(replacement)
					modified = True
				else:
					new_bases.append(base)

			if modified:
				try:
					cls.__bases__ = tuple(new_bases)
				except TypeError as e:
					print(f"LidarFrameEmulator skip base replace: {e}")

			cls._no_device_replaced = True

		replace_direct_bases(self.cls)

		original_init = self.cls.__init__

		def __new_init__(instance, *iargs, **ikwds):
			original_init(instance, *iargs, **ikwds)

		self.cls.__init__ = __new_init__

		original_destroy_node = self.cls.destroy_node

		def __new_destroy_node(instance):
			try:
				if getattr(instance, "lidar_emulator", None):
					instance.lidar_emulator.stop()
				original_destroy_node(instance)
			except Exception:
				pass

		self.cls.destroy_node = __new_destroy_node

		instance = self.cls(*args, **kwds)
		instance_id = id(instance)

		worker = self.workers.get(instance_id)
		if worker is None:
			worker = LidarEmulatorWorker(instance=instance, method=instance._lidar_callback)
			self.workers[instance_id] = worker
			instance.lidar_emulator = worker

		return instance


class LidarEmulatorWorker:
	def __init__(self, instance: Any, method: Callable) -> None:
		self.instance = instance
		self.method = method

		self.queue_maxsize = 1
		self.queue_group: dict[int, Queue] = {}

		self._running = threading.Event()
		self._reader_threads: list[threading.Thread] = []
		self._processor_thread: Optional[threading.Thread] = None

	def start(
		self,
		interval: float,
		lidar_id: int,
		lidar_source: Any,
		delay: float = 0.0,
		loop: bool = True,
	) -> None:
		self.queue_group[lidar_id] = Queue(maxsize=self.queue_maxsize)

		if delay > 0:
			time.sleep(delay)

		if not self._running.is_set():
			self._running.set()

		reader_thread = threading.Thread(
			target=self._read_loop,
			args=(interval, lidar_id, lidar_source, loop),
			daemon=True,
		)
		reader_thread.start()
		self._reader_threads.append(reader_thread)

		if self._processor_thread is None or not self._processor_thread.is_alive():
			self._processor_thread = threading.Thread(target=self._process_loop, daemon=True)
			self._processor_thread.start()

	def stop(self) -> None:
		self._running.clear()

		for reader_thread in self._reader_threads:
			if reader_thread and reader_thread.is_alive():
				reader_thread.join(timeout=2)

		if self._processor_thread and self._processor_thread.is_alive():
			self._processor_thread.join(timeout=2)

		self._reader_threads.clear()
		self.queue_group.clear()

	def _read_loop(self, interval: float, lidar_id: int, lidar_source: Any, loop: bool) -> None:
		frame_queue = self.queue_group[lidar_id]
		fc = FreqController(interval if interval and interval > 0 else 0.1)

		try:
			source_files = self._collect_source_files(lidar_source)
			if not source_files:
				print(f"LidarEmulatorWorker{lidar_id} no source files found: {lidar_source}")
				return

			while self._running.is_set():
				any_frame = False
				for source_file in source_files:
					if not self._running.is_set():
						break
					for msg in self._iter_pointcloud_messages(source_file):
						if not self._running.is_set():
							break

						any_frame = True
						fc.update()

						try:
							try:
								frame_queue.get_nowait()
							except Exception:
								pass
							frame_queue.put((msg, lidar_id), timeout=0.1)
						except Exception:
							pass

				if not any_frame:
					print(f"LidarEmulatorWorker{lidar_id} no readable frames in source files")
					break
				if not loop:
					print(f"LidarEmulatorWorker{lidar_id} playback finished once")
					break
		except Exception as e:
			print(f"LidarEmulatorWorker{lidar_id} read loop error: {e}")

	def _process_loop(self) -> None:
		fc = FreqController(0.04)
		while self._running.is_set():
			fc.update()
			try:
				for frame_queue in self.queue_group.values():
					msg, lidar_id = frame_queue.get_nowait()
					try:
						self.method(msg, lidar_id)
					except Exception:
						pass
			except Empty:
				pass

	def _collect_source_files(self, lidar_source: Any) -> list[Path]:
		suffixes = {".pcd", ".pcd2", ".npy", ".npz"}

		if isinstance(lidar_source, (list, tuple, set)):
			files: list[Path] = []
			for item in lidar_source:
				files.extend(self._collect_source_files(item))
			return sorted(files)

		source_path = Path(str(lidar_source))
		if source_path.is_dir():
			files = [p for p in source_path.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
			return sorted(files)

		if source_path.is_file() and source_path.suffix.lower() in suffixes:
			return [source_path]

		return []

	def _iter_pointcloud_messages(self, source_file: Path) -> Iterator[PointCloud2]:
		suffix = source_file.suffix.lower()
		if suffix == ".pcd":
			points = self._load_pcd_points(source_file)
			if points is not None:
				yield self._points_to_msg(points)
			return

		if suffix == ".npy":
			payload = np.load(source_file, allow_pickle=True)
			points = self._extract_points(payload)
			if points is not None:
				yield self._points_to_msg(points)
			return

		if suffix in (".npz", ".pcd2"):
			payload = np.load(source_file, allow_pickle=True)
			if isinstance(payload, NpzFile):
				try:
					for key in sorted(payload.files):
						points = self._extract_points(payload[key])
						if points is not None:
							yield self._points_to_msg(points)
				finally:
					payload.close()
				return

			points = self._extract_points(payload)
			if points is not None:
				yield self._points_to_msg(points)
			return

	def _load_pcd_points(self, source_file: Path) -> Optional[np.ndarray]:
		try:
			pcd = o3d.io.read_point_cloud(str(source_file))
			points = np.asarray(pcd.points, dtype=np.float32)
			if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 3:
				return None
			return points[:, :3]
		except Exception as e:
			print(f"LidarEmulatorWorker failed to read pcd {source_file}: {e}")
			return None

	def _extract_points(self, payload: Any) -> Optional[np.ndarray]:
		# 支持 np.save(dict(...), allow_pickle=True) 这类对象
		if isinstance(payload, np.ndarray) and payload.dtype == object and payload.shape == ():
			payload = payload.item()

		if isinstance(payload, dict):
			for key in ("points", "pointcloud", "xyz", "arr", "data"):
				if key in payload:
					payload = payload[key]
					break

		if not isinstance(payload, np.ndarray):
			return None

		points = np.asarray(payload)
		if points.ndim == 1:
			points = points.reshape(-1, 3)
		if points.ndim != 2 or points.shape[0] == 0:
			return None
		if points.shape[1] < 3:
			return None

		return points[:, :3].astype(np.float32, copy=False)

	def _points_to_msg(self, points: np.ndarray) -> PointCloud2:
		header = Header()
		header.stamp = self.instance.get_clock().now().to_msg()
		header.frame_id = "lidar_emulator"
		return pc2.create_cloud_xyz32(header, points.tolist())
