from multiprocessing import Process, Queue
from queue import Empty, Full
import time
import traceback
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru._logger import Logger as _Logger
from regex import P

from algl_spreader_collision_detect_package.workers.laser_detect_worker import LaserDetectWorker
from algl_spreader_collision_detect_package.utils.anti_bowling_detector import AntiBowlingDetector
from algl_spreader_collision_detect_package.utils.laser_save_service import LaserSaveService
from algl_spreader_collision_detect_package.data_base import SpreaderCollisionInputData, SpreaderCollisionOutputData, SpreaderCollisionWorkerContext
from algorithms_package.configs.algl_config_base import AlglSpreaderCollisionDetectConfig

from rtg_common_package.loggers.logger_utils import bind_global_logger


class LaserDetectProcess(Process):
    """
        雷达检测子进程
    """
    def __init__(self, worker_contexts: list[SpreaderCollisionWorkerContext]):
        super().__init__()
        self.ALGL_CONFIG: AlglSpreaderCollisionDetectConfig = get_algl_config()
        self.worker_contexts: list[SpreaderCollisionWorkerContext] = worker_contexts

        self.debug_save_root = "./debug_img_save/spreader_collision"
        self.laser_save_service = None

        self.worker_threads = []
        
    def init_logger(self):
        self.logger: _Logger = bind_global_logger(
            module='algl_spreader_collision_detect_node',
            log_format=self.ALGL_CONFIG.LOG_FORMAT,
            log_level=self.ALGL_CONFIG.LOG_LEVEL,
            log_sink=self.ALGL_CONFIG.LOG_SINK,
            log_rotation=self.ALGL_CONFIG.LOG_ROTATION,
            log_retention=self.ALGL_CONFIG.LOG_RETENTION
        )
        
    def run(self):
        """
        启动进程
        """
        try:
            self.init_logger()

            for context in self.worker_contexts:
                worker = LaserDetectWorker(self.ALGL_CONFIG, context, self.logger)
                self.worker_threads.append(worker)
                worker.start()
        except Exception as e:
            print(f"雷达检测子进程异常退出: {e}")
            raise e
        
    def close(self):    
        for worker in self.worker_threads:
            if worker.is_alive():
                worker.join(timeout=1)

        super().close()