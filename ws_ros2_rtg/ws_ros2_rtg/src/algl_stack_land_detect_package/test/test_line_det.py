import cv2
import numpy as np
from multiprocessing import Queue, Process
from algl_stack_land_detect_package.algl_stack_land_detect_mul_node import StackLandImageProcess
from rtg_algorithm_interfaces.msg import (TruckDetectMsg, ContainerPos, ImageData,
                                          RecognizeResult, GuidTask, GuidRes)
import copy
from algorithms_package.algorithms.yolov8.predictor.kpt_predictor import YOLOv8Pose
from algorithms_package.algorithms.yolov8.predictor.det_predictor import YOLOv8Det
from algorithms_package.configs import config_det_stackland_v8, config_kpt_cntr_corner


def test_c6():
    img_queue, res_queue = Queue(maxsize=4), Queue(maxsize=4)
    test_process = StackLandImageProcess(img_queue, res_queue, worker_id=0)
    test_process.stack_land_detector = YOLOv8Det.from_config(config_det_stackland_v8) 
    test_process.corner_kpts_predictor = YOLOv8Pose.from_config(config_kpt_cntr_corner)

    img = cv2.imread("./src/algl_stack_land_detect_package/test_data/c6.jpg")
    cam_id = "17"

    res = test_process.stack_land_detector.infer(img)[0]
    boxes = res.boxes.data.cpu().numpy() # type: ignore
    print(boxes)

    test_process._boxes_process(boxes, cam_id)
    print(test_process.res_match[cam_id])

    # test_process._debug_img_save()

def test_fitter():
    from algl_stack_land_detect_package.utils.pos_fitter import RectFitter
    rect_fitter = RectFitter(spreader_20_flag=False, spreader_40_flag=True, output_height=2.9)
    print(rect_fitter.FIXED_LU_CAMERA)
    x, y, theta = rect_fitter.fit(
                    lu = [914, 546], ld = [918, 579],
                    ru = [1049, 523], rd = [1049, 603], )
    print(x, y, theta)

    x, y, theta = rect_fitter.fit(
                    lu = [903, 530], ld = [907, 569],
                    ru = [1040, 505], rd = [1038, 584], )
    print(x, y, theta)