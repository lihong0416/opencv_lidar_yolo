# from algorithms_package.algorithms.ppocr.paddlev5_cntr_ocr import OCR_Process as Cntr_OCR_Process
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

from algorithms_package.algorithms.yolov5.detector import YOLOv5Detector
from algorithms_package.algorithms.ppocr.infer_det_rec import OCR_process
from algorithms_package.configs import config_det_guid_c22, config_det_guid
import cv2
import time
# det_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/PP-OCRv5_server_det_infer"
# rec_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/PP-OCRv5_server_rec_infer"
# cntr_ocr_rec = Cntr_OCR_Process(det_model_dir, rec_model_dir)
config = {
    'ocr_det_config': '/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/configs/car_num_det_r50_db++td_tr.yml',
    'ocr_rec_config': '/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/configs/car_num_en_PP-OCRv4_rec.yml'
}

car_front_detector_c22 = YOLOv5Detector.from_config(config_det_guid_c22)
car_ocr_rec = OCR_process(config)

img = cv2.imread('/home/dnt/ws_ros2_rtg/src/algl_truck_ocr_package/test/c9_head.jpg')
res = car_ocr_rec.process_car_imgs([img])
print(res)
# for i in range(20):
# t1 = time.time()
# result_dict = cntr_ocr_rec.process_imgs([img])
# print(time.time() - t1)
# print(result_dict)
