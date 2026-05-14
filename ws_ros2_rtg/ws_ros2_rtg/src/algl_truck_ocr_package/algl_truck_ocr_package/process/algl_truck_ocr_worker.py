import copy
import os
import threading
import traceback

import cv2
from typing import Optional
import numpy as np

from algl_truck_ocr_package.data import DetectWorkerContext, TruckOCRInputData, TruckOCROutputData, TruckOCRResult
from algorithms_package.algl_utils.ImageProcess import ImageProcess

from algl_truck_detect_package.data_objects import ImageInfo, TruckAlglResult

from algl_truck_detect_package.services.TruckResultStabService import AlglFieldStabilizer

from py_common_package.utils.multi_process_util import put_queue_data

from algorithms_package.algorithms.ppocr.paddlev5_cntr_ocr import OCR_Process


class TruckOCRWorker(threading.Thread):
    """集卡OCR箱号、IOS识别Worker线程"""

    def __init__(self, ocr_model, context: DetectWorkerContext):
        super().__init__()
        self.ocr_model: OCR_Process = ocr_model
        self.context: DetectWorkerContext = context

        self.container_code: TruckAlglResult = TruckAlglResult()
        self.container_code_stab: AlglFieldStabilizer = AlglFieldStabilizer()

        self.container_iso: TruckAlglResult = TruckAlglResult()
        self.contaniner_iso_stab: AlglFieldStabilizer = AlglFieldStabilizer()

        self.image_process = ImageProcess()

        self.debug_save_dir = "/home/dnt/ws_ros2_rtg/debug_img_save/truck_ocr"
        self.enable_debug_save = True  # 是否启用Debug图片保存

    def run(self):
        input_queue = self.context.input_queue
        output_queue = self.context.output_queue
        try:
            while True:
                try:
                    item: TruckOCRInputData = input_queue.get()
                    process_result: TruckOCROutputData = self._obj_process(item)
                    put_queue_data(output_queue, process_result)
                except (EOFError, OSError):
                    # 主进程关闭了队列 / 管道断开，认为是退出信号
                    print(
                        f"[Worker-{self.context.worker_type}] queue {self.context.camera_id} detected EOF, exiting worker thread."
                    )
                    break
                except Exception as e:
                    print(f"container_ocr detect exception: {e}: {str(traceback.format_exc())}")
        except Exception as e:
            print(f"集卡OCR箱号、ISO识别Worker线程异常退出: {e}")
            raise e

    def _obj_process(self, input_data: TruckOCRInputData) -> TruckOCROutputData:
        """
        目标后处理函数
        """
        cid = input_data.camera_id
        container_id = input_data.container_id
        img = input_data.image
        container_fr = input_data.container_fr

        if img is None:
            self.reset_all_stab()
            return self._make_output(cid, container_fr, [])
        
        if not container_id:
            self.reset_all_stab()

        # 获取集装箱号识别结果
        result_dict = self.ocr_model.process_imgs([img])
        result_list: list[TruckOCRResult] = []

        code_result = self.get_code_result(cid, img, result_dict)
        if code_result is not None:
            result_list.append(code_result)

        # 获取集装箱ISO识别结果
        iso_result = self.get_iso_result(cid, img, result_dict)
        if iso_result is not None:
            result_list.append(iso_result)

        # 箱号或ios有结果，debug存图
        if self.enable_debug_save and result_list:
            self.debug_img_save(result_dict, img, cid)

        return self._make_output(cid, container_fr, result_list)

    def get_code_result(self, cam_id, img, result_dict) -> Optional[TruckOCRResult]:
        """
        获取集装箱代码识别结果
        """
        rec_str = result_dict["cntr_num"]["rec_str"]
        if rec_str:
            algl_result = TruckAlglResult(
                state=1,
                confident=(
                    result_dict["cntr_num"]["rec_score"][0]
                    if isinstance(result_dict["cntr_num"]["det_box"], list)
                    else result_dict["cntr_num"]["rec_score"]
                ),
                result=rec_str,
            )

            algl_result, changed = self.container_code_stab.update_with_changed(algl_result)

            if changed:
                image_p, time_stamp = self.image_process._save_ocr_img(img, result_dict, "truck_ocr_node", cam_id)
                algl_result.image = ImageInfo(image_path=image_p,datetime=time_stamp)

            return TruckOCRResult(key="container_code", value=algl_result)
        else:
            self.container_code_stab.reset()

        return None

    def get_iso_result(self, cam_id, img, result_dict) -> Optional[TruckOCRResult]:
        """
        获取集装箱IOS识别结果
        """
        rec_str = result_dict["iso"]["rec_str"]
        if rec_str:
            algl_result = TruckAlglResult(
                state=1,
                confident=result_dict["iso"]["rec_score"],
                result=rec_str,
            )

            algl_result, changed = self.contaniner_iso_stab.update_with_changed(algl_result)

            if changed:
                image_p, time_stamp = self.image_process._save_ocr_img(img, result_dict, "truck_ocr", cam_id)
                algl_result.image = ImageInfo(image_path=image_p,datetime=time_stamp)

            return TruckOCRResult(key="container_iso", value=algl_result)
        else:
            self.contaniner_iso_stab.reset()

        return None

    def _make_output(self, cid: str, container_fr: str, result_list: list[TruckOCRResult]):
        return TruckOCROutputData(camera_id=cid, container_fr=container_fr, result_list=result_list)

    def reset_all_stab(self):
        self.container_code_stab.reset()
        self.contaniner_iso_stab.reset()

    def debug_img_save(self, res, img, cam_id):
        cntr_det_boxes = res["cntr_num"]["det_box"]
        cntr_rec_str = res["cntr_num"]["rec_str"]
        cntr_rec_scores = res["cntr_num"]["rec_score"]
        iso_det_boxes = res["iso"]["det_box"]
        iso_rec_str = res["iso"]["rec_str"]
        iso_rec_scores = res["iso"]["rec_score"]
        debug_img = copy.deepcopy(img)
        self.draw_ocr_4point(cntr_det_boxes, cntr_rec_scores, cntr_rec_str, debug_img, cam_id)
        self.draw_ocr_4point(iso_det_boxes, iso_rec_scores, iso_rec_str, debug_img, cam_id)

    def draw_ocr_4point(self, det_boxes, rec_scores, rec_str, img, cam):
        if isinstance(rec_scores, list):
            for idx, (box, score) in enumerate(zip(det_boxes, rec_scores)):
                if box is not None and len(box) == 4:
                    pts = box.reshape((-1, 1, 2)).astype(int)
                    debug_img = cv2.polylines(img, [pts], isClosed=True, color=(128, 128, 0), thickness=2)
                    # 绘制 OCR 字符串和置信度
                    cv2.putText(
                        debug_img,
                        f"{rec_str} : {str(score)[:4]}",
                        tuple(box[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (128, 128, 0),
                        2,
                    )
                    save_dir = self.debug_save_dir
                    os.makedirs(save_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(save_dir, f"{cam}_side_ocr_{idx}.jpg"), debug_img)
        else:
            box = np.array(det_boxes)
            if box is not None and len(box) == 4:
                score = rec_scores
                pts = box.reshape((-1, 1, 2)).astype(int)
                debug_img = cv2.polylines(img, [pts], isClosed=True, color=(128, 128, 0), thickness=2)
                cv2.putText(
                    debug_img,
                    f"{rec_str} : {str(score)[:4]}",
                    tuple(box[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (128, 128, 0),
                    2,
                )
                save_dir = self.debug_save_dir
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f"{cam}_side_ocr.jpg"), debug_img)
