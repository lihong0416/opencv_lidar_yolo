import copy
import os
import threading
import traceback

import cv2
from algl_truck_ocr_package.data import TruckOCRResult
from algl_truck_ocr_package.data import DetectWorkerContext, TruckOCRInputData, TruckOCROutputData, ContainerTypeEnum, TruckOCRResult
from algorithms_package.algl_utils.ImageProcess import ImageProcess

from algl_truck_detect_package.services.TruckResultStabService import AlglFieldStabilizer
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector

from algl_truck_detect_package.data_objects import TruckAlglResult, ImageInfo

from py_common_package.utils.multi_process_util import put_queue_data

class TruckDetectWorker(threading.Thread):
    """集卡OCR集装箱类型检测Worker线程"""
    def __init__(self, cls_model: YOLOv5Detector, context: DetectWorkerContext):
        super().__init__()
        self.cls_model: YOLOv5Detector = cls_model
        self.context: DetectWorkerContext = context
        
        self.container_type_stab: AlglFieldStabilizer = AlglFieldStabilizer()

        self.image_process = ImageProcess()
        
        self.debug_save_dir = "/home/dnt/ws_ros2_rtg/debug_img_save/truck_ocr/cntr_cls"
        self.enable_debug_save = True  # 是否启用Debug图片保存

    def run(self):
        try:
            input_queue = self.context.input_queue
            output_queue = self.context.output_queue
            while True:
                try:
                    item: TruckOCRInputData = input_queue.get()
                    process_result: TruckOCROutputData = self._obj_process(item)
                    put_queue_data(output_queue, process_result)
                except (EOFError, OSError):
                    # 主进程关闭了队列 / 管道断开，认为是退出信号
                    print(f"[Worker-{self.context.worker_type}] queue {self.context.camera_id} detected EOF, exiting worker thread.")
                    break
                except Exception as e:
                    print(f"container_type detect exception: {e}: {str(traceback.format_exc())}")
        except Exception as e:
            print(f"集卡OCR集装箱类型检测Worker线程异常退出: {e}")
            raise e
        
    def _obj_process(
        self, input_data: TruckOCRInputData
    ) -> TruckOCROutputData:
        """
        目标后处理函数
        """
        cid = input_data.camera_id
        container_id = input_data.container_id
        img = input_data.image
        container_fr = ''

        if img is None:
            self.container_type_stab.reset()
            return self._make_output(cid, container_fr, [])

        if not container_id:
            self.container_type_stab.reset()

        obj_lst = self.cls_model.infer([img])[0]
        # 取置信度最高的
        best = max(obj_lst, key=lambda x: x[2], default=None) 

        if best is None:
            self.container_type_stab.reset()
            return self._make_output(cid, container_fr, [])

        class_id, class_name, score, p1p2, oxywh = best
        container_type: TruckAlglResult = TruckAlglResult(state=1, confident=score, result=ContainerTypeEnum.get_value_by_name(class_name))

        if self.enable_debug_save:
            self.debug_img_save(obj_lst, img, cid)

        container_type, changed = self.container_type_stab.update_with_changed(container_type)
        if changed:
            image_p, time_stamp = self.image_process._save_yolo_img(obj_lst, img, 'truck_ocr', cid)
            container_type.image = ImageInfo(image_path=image_p,datetime=time_stamp)

        return self._make_output(cid, container_fr, [TruckOCRResult(
            key='container_type',
            value=container_type
        )])
    
    def _make_output(self, cid: str, container_fr: str, result_list: list[TruckOCRResult]):
        return TruckOCROutputData(
            camera_id=cid,
            container_fr=container_fr,
            result_list=result_list
        )

    def debug_img_save(self, res, img, cam_id):
        for class_id, class_name, score, p1p2, oxywh in res:
            debug_img = copy.deepcopy(img)
            debug_img = cv2.rectangle(debug_img, 
                            (p1p2[0], p1p2[1]), 
                            (p1p2[2], p1p2[3]), 
                            (128, 128, 0), 5)
            debug_img = cv2.putText(debug_img, str(class_name) \
                                    +":"+str(score)[:4], 
                                    (p1p2[2], p1p2[3]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (128, 128, 0), 2)
            save_dir = self.debug_save_dir
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f'{cam_id}_cntr_cls.jpg'), debug_img)