
from multiprocessing import Process
import threading

from algl_person_detect_package.data import DetectWorkerContext

from algl_person_detect_package.process.gantry_detect_worker import GantryDetectWorker

from algl_person_detect_package.process.model_pool import ModelPool
from algl_person_detect_package.utils.enum import CameraViewType
from algorithms_package.algorithms.yolov8.predictor.det_predictor_track import YOLOv8Track
# 暂时屏蔽分类模型
# from algorithms_package.algorithms.yolov8.predictor.cls_predictor import YOLOv8Classify
from algorithms_package.configs import (
    # config_cls_person_v8,  # 暂时屏蔽分类模型配置
    config_det_person_highview_v8,config_det_person_lowview_v8
) 

class GantryDetectProcess(Process):
    """车道侧人员检测进程，主要用于线程管理和模型池管理"""
    def __init__(self, camera_view_type: CameraViewType, contexts: list[DetectWorkerContext]):
        super().__init__(daemon=True)
        self.camera_view_type = camera_view_type
        self.contexts = contexts
        self.max_pool_size = 1  # 模型池最大容量
        self.detector_model_pool = None
        # 暂时屏蔽分类模型池
        # self.cls_model_pool = None
        self.cls_model_pool = None  # 保留变量但不再使用
        self.worker_threads = []

    def run(self):
        
        try:
            self.detector_model_pool = ModelPool(pool_size=self.max_pool_size)
            # 暂时屏蔽分类模型池初始化
            # self.cls_model_pool = ModelPool(pool_size=self.max_pool_size)
            self.cls_model_pool = None  # 不再初始化分类模型池

            self.load_models()

            for context in self.contexts:
                worker = GantryDetectWorker(self.detector_model_pool, self.cls_model_pool, context)
                self.worker_threads.append(worker)
                worker.start()
        except Exception as e:
            print(f"车道侧人员检测进程启动失败: {e}")
            raise e

    def load_models(self):
        # 初始化模型池

        if self.detector_model_pool is None:
            raise ValueError("检测模型池未初始化")
        # 暂时屏蔽分类模型池检查
        # if self.cls_model_pool is None:
        #     raise ValueError("分类模型池未初始化")

        for i in range(self.max_pool_size):
            match self.camera_view_type:
                case CameraViewType.OVERHEAD:
                    # 俯视
                    detector_model = YOLOv8Track.from_config(config_det_person_highview_v8)
                    self.detector_model_pool.release_model(detector_model)
                case CameraViewType.SIDEVIEW:
                    # 侧视
                    detector_model = YOLOv8Track.from_config(config_det_person_lowview_v8)
                    self.detector_model_pool.release_model(detector_model)
                case _:
                    raise ValueError(f"未知的相机视角类型: {self.camera_view_type}")
            
            # 暂时屏蔽分类模型加载
            # cls_model = YOLOv8Classify.from_config(config_cls_person_v8)
            # self.cls_model_pool.release_model(cls_model)
