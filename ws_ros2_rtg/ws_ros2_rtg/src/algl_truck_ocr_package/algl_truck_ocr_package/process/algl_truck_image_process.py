from multiprocessing import Process
from algl_truck_ocr_package.data import DetectWorkerContext, WorkerType
from algorithms_package.configs import config_det_cntr_cls
import cv2

class TruckOCRProcess(Process):
    """集卡OCR子进程，主要用于线程管理和模型管理"""
    def __init__(self, contexts: list[DetectWorkerContext]):
        super().__init__()
        self.contexts: list[DetectWorkerContext] = contexts
        self.ocr_model = None
        self.cls_model = None
        self.worker_threads = []

    def run(self):
        
        try:
            from algl_truck_ocr_package.process.algl_truck_detect_worker import TruckDetectWorker
            from algl_truck_ocr_package.process.algl_truck_ocr_worker import TruckOCRWorker

            self.load_models()

            for context in self.contexts:
                match context.worker_type:
                    case WorkerType.TRUCK_OCR_WORKER:
                        if self.ocr_model is not None:
                            worker = TruckOCRWorker(self.ocr_model, context)
                            self.worker_threads.append(worker)
                            worker.start()
                    case WorkerType.TRUCK_CLS_WORKER:
                        if self.cls_model is not None:
                            worker = TruckDetectWorker(self.cls_model, context)
                            self.worker_threads.append(worker)
                            worker.start()
                    case _:
                        print(f"未知的工作线程类型: {context.worker_type}")
        except Exception as e:
            print(f"集卡OCR检测进程启动失败: {e}")
            raise e
        
    def load_models(self):
        # 初始化模型池
        from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
        self.cls_model = YOLOv5Detector.from_config(config_det_cntr_cls) # 集装箱分类模型

        from algorithms_package.algorithms.ppocr.paddlev5_cntr_ocr import OCR_Process as Cntr_OCR_Process
        det_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/cntr_det_infer_PP-OCRv5_server"
        rec_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/cntr_rec_infer_PP-OCRv5_server"
        self.ocr_model = Cntr_OCR_Process(det_model_dir, rec_model_dir) # 箱号识别模型

        cv2.setNumThreads(8)