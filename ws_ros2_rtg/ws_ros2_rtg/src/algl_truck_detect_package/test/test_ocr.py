import time
from multiprocessing import Queue
from rtg_algorithm_interfaces.msg import (GuidTask)
import cv2
from algorithms_package.algorithms.sort.sort import *
import sys
from algl_truck_detect_package.algl_truck_detect_mul_node_new import TruckDetectProcess, TruckIDProcess
from rtg_algorithm_interfaces.msg import (GuidTask)


def test_truck_id():
   
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy import node
    rclpy.init(args=None)
    
    input_queue, res_queue, truck_crop_queue, num_queue = Queue(), Queue(), Queue(), Queue()
    sys.stdout.flush()
    t_process = TruckDetectProcess(input_queue, res_queue, truck_crop_queue, worker_id=2)
    ocr_process = TruckIDProcess([truck_crop_queue, truck_crop_queue, truck_crop_queue], 
                                 [num_queue, num_queue, num_queue], worker_id=1)
    ocr_process.load_model()
    c8_img = cv2.imread("./src/algl_truck_detect_package/test_data/c8_f20.jpg")
    c9_img = cv2.imread("./src/algl_truck_detect_package/test_data/c9_f20.jpg")
    c22_img = cv2.imread("./src/algl_truck_detect_package/test_data/c22_f20.jpg")

    t_process.guid_task = GuidTask(
            in_guid=True, # 引导状态
            lane_id='00', # 车道号 
            pick_or_drop=1, # 抓放箱 1-pick 2-drop
            truck_id='JV1', # 
            ignore_truck=False,
            cntr_size=20,
            truck_pos='rear', # front
            truck_type='ITK'
        )
    
    cam_id = str(38)
    # (img, cam_id, self.guid_task, use_guid, last_send_res) = self.input_queue.get(timeout=0.1)   
    # self.last_send_res = last_send_res 
    img = t_process.image_process.rectify_frame(c22_img, str(cam_id))
    obj_lst = t_process.guid_detector.infer([img])[0]
    print(cam_id, time.time(), obj_lst)
    if len(obj_lst) > 0:
        t_process._get_track_id(obj_lst, cam_id)
        t_process._parsing_res(obj_lst, cam_id, img)   

    (img, camera_id, task) = t_process.truck_crop_queue.get(timeout=0.1)
    ocr_process._car_num(img, camera_id)    
    print(ocr_process.truck_id_res[camera_id])