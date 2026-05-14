import sys
from unittest.mock import MagicMock

import os
if "XDG_RUNTIME_DIR" not in os.environ:
    os.environ["XDG_RUNTIME_DIR"] = "/tmp/runtime-root"
    os.makedirs(os.environ["XDG_RUNTIME_DIR"], exist_ok=True)

mock_sdk = MagicMock()
mock_sdk.NetClient = MagicMock()
sys.modules['HCNetSDK'] = mock_sdk
globals()['NetClient'] = mock_sdk.NetClient  # 确保 hv_device.py 能找到


import cv2
import numpy as np
from multiprocessing import Queue, Process
from algl_truck_detect_package.algl_truck_detect_mul_node import TruckDetectProcess, TruckDetectNode
from rtg_algorithm_interfaces.msg import (TruckDetectMsg, ContainerPos, ImageData,
                                          RecognizeResult, GuidTask, GuidRes)
import copy

def test_front():
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy import node
    rclpy.init(args=None)
    input_queue, res_queue = Queue(), Queue()
    sys.stdout.flush()
    t_process = TruckDetectProcess(input_queue, res_queue, worker_id=2)
    t_node = TruckDetectNode(img_queue_list=[input_queue, input_queue, input_queue], 
                             res_queue_list=[res_queue, res_queue, res_queue])

    img_c8 = cv2.imread("./src/algl_truck_detect_package/test_data/c8_r20.jpg")
    img_c9 = cv2.imread("./src/algl_truck_detect_package/test_data/c9_r20.jpg")
    img_c22 = cv2.imread("./src/algl_truck_detect_package/test_data/c22_r20.jpg")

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
    img_c8 = t_node.image_process.rectify_frame(img_c22, cam_id)
    obj_lst = t_process.guid_detector.infer([img_c8])[0]
    print(obj_lst)
    
    if len(obj_lst) > 0:
        t_process._get_track_id(obj_lst, cam_id)
        t_process._parsing_res(obj_lst, cam_id, img_c8)   
                
        if t_process.det_res_dict[cam_id]['has_truck']:
            t_process._itk_or_otk(cam_id, img_c8)
            conf_truck_dir = t_process.det_res_dict[cam_id]["truck_head_conf"]
            t_process._get_truck_direction(img_c8, conf_truck_dir, cam_id)
            # 带箱状态判断与切换相机有关
            conf_load_state = t_process.det_res_dict[cam_id]["truck_head_conf"] # notice: 用车头置信度替代, 待实现
            t_process._get_load_state(cam_id, img_c8, conf_load_state)
            sys.stdout.flush()
            # 得到前后箱信息（单双箱20）
            if len(t_process.guid_pos_dict[cam_id]['20_cntr']) > 0:
                t_process._judge_f_r_container((cam_id))
                if len(t_process.guid_pos_dict[cam_id]['20_cntr']) > 1:
                    if len(t_process.guid_pos_dict[cam_id]['f_container']) > 0 and len(t_process.guid_pos_dict[cam_id]['r_container']) > 0:
                        t_process.det_res_dict[cam_id]['container_gap'] = abs(t_process.guid_pos_dict[cam_id]['f_container'][0] - t_process.guid_pos_dict[cam_id]['r_container'][0]) * 0.0158
            else:
                if t_process.det_res_dict[cam_id]['truck_load_state']['result'] == '111' or t_process.det_res_dict[cam_id]['truck_load_state']['result'] == '121':
                    if len(t_process.guid_pos_dict[cam_id]['huge_cntr']) > 0:
                        t_process.guid_pos_dict[cam_id]['f_container'] = t_process.guid_pos_dict[cam_id]['huge_cntr'][0]
            # 计算扭角

            if len(t_process.guid_pos_dict[cam_id]['f_container']) > 0:
                t_process.det_res_dict[cam_id]['container_pos']['cntr1']['container_x'] = copy.deepcopy(t_process.guid_pos_dict[cam_id]['f_container'])[0]
                t_process.det_res_dict[cam_id]['container_pos']['cntr1']['container_y'] = copy.deepcopy(t_process.guid_pos_dict[cam_id]['f_container'])[1]
            
            if len(t_process.guid_pos_dict[cam_id]['r_container']) > 0:
                t_process.det_res_dict[cam_id]['container_pos']['cntr2']['container_x'] = copy.deepcopy(t_process.guid_pos_dict[cam_id]['r_container'])[0]
                t_process.det_res_dict[cam_id]['container_pos']['cntr2']['container_y'] = copy.deepcopy(t_process.guid_pos_dict[cam_id]['r_container'])[1]
            t_process._calc_rad(cam_id)

        if t_process.guid_task is not None:
            t_process._get_guid_res(cam_id, t_process.det_res_dict[cam_id]["truck_direction"]["result"])
        
        t_process._debug_img_save(img_c8, obj_lst, cam_id)
        # self.output_queue.put((cam_id, self.guid_pos_dict[cam_id], self.det_res_dict[cam_id], self.guid_res_dict[cam_id]), timeout=0.1)
        print(cam_id, t_process.guid_pos_dict[cam_id], '\n', t_process.det_res_dict[cam_id], '\n', t_process.guid_res_dict[cam_id])


if __name__ == '__main__':
    test_front()