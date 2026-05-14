import sys
from unittest.mock import MagicMock
import time
# # mock HCNetSDK 避免依赖
# sys.modules['HCNetSDK'] = MagicMock()
import os
if "XDG_RUNTIME_DIR" not in os.environ:
    os.environ["XDG_RUNTIME_DIR"] = "/tmp/runtime-root"
    os.makedirs(os.environ["XDG_RUNTIME_DIR"], exist_ok=True)

# mock HCNetSDK 以及 NetClient
mock_sdk = MagicMock()
mock_sdk.NetClient = MagicMock()
sys.modules['HCNetSDK'] = mock_sdk
globals()['NetClient'] = mock_sdk.NetClient  # 确保 hv_device.py 能找到


import cv2
import numpy as np
from multiprocessing import Queue, Process
from algl_truck_ocr_package.algl_truck_ocr_mul_node import TruckOcrImageProcess, TruckOcrNode
from rtg_algorithm_interfaces.msg import (TruckDetectMsg, ContainerPos, ImageData,
                                          RecognizeResult, GuidTask, GuidRes)
import copy

def draw_ocr_4point(det_boxes, rec_scores, rec_str, img, cam):
    if isinstance(rec_scores, list):
        for idx, (box, score) in enumerate(zip(det_boxes, rec_scores)):
            if box is not None and len(box) == 4:
                pts = box.reshape((-1, 1, 2)).astype(int)
                debug_img = cv2.polylines(img, [pts], isClosed=True, color=(255, 0, 255), thickness=2)
                # 绘制 OCR 字符串和置信度
                cv2.putText(debug_img, f"{rec_str} : {str(score)[:4]}", 
                            tuple(box[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 255), 2)
                save_dir = './debug_img_save/truck_ocr'
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f'{cam}side_ocr_{idx}.jpg'), debug_img)
    else:
        box = np.array(det_boxes)
        if box is not None and len(box) == 4:
            score = rec_scores
            pts = box.reshape((-1, 1, 2)).astype(int)
            debug_img = cv2.polylines(img, [pts], isClosed=True, color=(255, 0, 255), thickness=2)
            cv2.putText(debug_img, f"{rec_str} : {str(score)[:4]}", 
                        tuple(box[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 255), 2)
            save_dir = './debug_img_save/truck_ocr'
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f'{cam}_ocr.jpg'), debug_img)


def debug_img_save(res, img, cam, task):
    if task == 'car_num':
        debug_img = copy.deepcopy(img)
        debug_img = cv2.rectangle(debug_img, 
                    res['car_num']['det_box'][0], 
                    res['car_num']['det_box'][1], 
                    (128, 128, 0), 5)
        debug_img = cv2.putText(debug_img, res['car_num']['rec_str'] \
                                +":"+str(res['car_num']['rec_score'])[:4], 
                                res['car_num']['det_box'][1], cv2.FONT_HERSHEY_SIMPLEX, 1.2, (128, 128, 0), 2)
        save_dir = './debug_img_save/truck_ocr'
        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(save_dir, f'{cam}_truck_num.jpg'), debug_img)
    elif task == 'cntr_cls':
        for class_id, class_name, score, p1p2, oxywh in res:
            debug_img = copy.deepcopy(img)
            debug_img = cv2.rectangle(debug_img, 
                            (p1p2[0], p1p2[1]), 
                            (p1p2[2], p1p2[3]), 
                            (128, 128, 0), 5)
            debug_img = cv2.putText(debug_img, str(class_name) \
                                    +":"+str(score)[:4], 
                                    (p1p2[2], p1p2[3]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (128, 128, 0), 2)
            save_dir = './debug_img_save/cntr_cls'
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f'{cam}_cntr_cls.jpg'), debug_img)

    elif task == 'cntr_num':
        cntr_det_boxes = res['cntr_num']['det_box']
        cntr_rec_str = res['cntr_num']['rec_str']
        cntr_rec_scores = res['cntr_num']['rec_score']
        iso_det_boxes = res['iso']['det_box']
        iso_rec_str = res['iso']['rec_str']
        iso_rec_scores = res['iso']['rec_score']
        debug_img = copy.deepcopy(img)
        draw_ocr_4point(cntr_det_boxes, cntr_rec_scores, cntr_rec_str, debug_img, cam)
        draw_ocr_4point(iso_det_boxes, iso_rec_scores, iso_rec_str, debug_img, cam)

def test():
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy import node
    rclpy.init(args=None)
    input_queue, res_queue = Queue(), Queue()
    sys.stdout.flush()
    t_process = TruckOcrImageProcess(input_queue, res_queue, worker_id=1)
    t_node = TruckOcrNode(img_queue_list=[input_queue, input_queue, input_queue, input_queue], 
                             res_queue_list=[res_queue, res_queue, res_queue, res_queue])

    img = cv2.imread("/home/dnt/ws_ros2_rtg/src/algl_truck_ocr_package/test/cntr_cls.jpg")
    task = 'cntr_cls' # cntr_num 23/24 2,3/ cntr_cls 38 1/ car_num 38 0
    cam_id = str(38)
    img = t_node.image_process.rectify_frame(img, cam_id)
    
    if task == 'car_num':
        result_dict = t_process.car_ocr_rec.process_car_imgs([img])
        if result_dict['car_num']['rec_str'] is not None and result_dict['car_num']['rec_str'] != "":
            debug_img_save(result_dict, img, cam_id, task)
            if 500 < result_dict['car_num']['det_box'][0][0] < 3300:
                t_process.rec_res['truck_id'] = {
                    'state': 1,
                    'confident': result_dict['car_num']['rec_score'],
                    'result': result_dict['car_num']['rec_str'],
                    'images': {
                        'image': '',
                        'datetime': 0
                    }
                }

            if t_process.compare_rec_res('truck_id'):
                image_p, time_stamp = t_process.image_process._save_ocr_img(img, result_dict, "truck_ocr_node", str(cam_id))
                t_process.rec_res['truck_id']['images'] = {
                    'image': image_p,
                    'datetime': time_stamp
                }
                if t_process.output_queue.qsize() > 2:
                    t_process.output_queue.get(timeout=0.1)
                t_process.output_queue.put((cam_id, t_process.rec_res), timeout=0.1)
    
    elif task == 'cntr_cls':
        obj_lst = t_process.cntr_cls_detector.infer([img])[0]
        print(obj_lst)
        # 0=普通箱      1=冷藏箱  4=开顶箱     3=罐箱  5=框架箱   2=危险品箱  6=散货箱 99=其他
        # DC普通集装箱, RC冷藏箱, OT开顶集装箱, TK罐箱, FR框架箱, FC平板集装箱
        if len(obj_lst) > 0:
            debug_img_save(obj_lst, img, cam_id, task)
            t_process.rec_res['container_type']['state'] = 1
            for class_id, class_name, score, p1p2, oxywh in obj_lst:      
                t_process.rec_res['container_type']['confident'] = score
                if class_name == 'DC':
                    t_process.rec_res['container_type']['result'] = '0'
                elif class_name == 'RC':
                    t_process.rec_res['container_type']['result'] = '1'
                elif class_name == 'OT':
                    t_process.rec_res['container_type']['result'] = '4'
                elif class_name == 'TK':
                    t_process.rec_res['container_type']['result'] = '3'
                elif class_name == 'FR':
                    t_process.rec_res['container_type']['result'] = '5'
                elif class_name == 'FC':
                    t_process.rec_res['container_type']['result'] = '99'
        else:
            t_process.rec_res['container_type']['state'] = 0
        
        if t_process.compare_rec_res('container_type'):
            image_p, time_stamp = t_process.image_process._save_yolo_img(obj_lst, img, 'truck_ocr', str(cam_id))
            t_process.rec_res['container_type']['images'] = {
                'image': image_p,
                'datetime': time_stamp
            }
            if t_process.output_queue.qsize() > 2:
                    t_process.output_queue.get(timeout=0.1)
            t_process.output_queue.put((cam_id, t_process.rec_res), timeout=0.1)

    elif task == 'cntr_num':
        result_dict = t_process.cntr_ocr_rec.process_imgs([img])
        print(result_dict)
        if result_dict['cntr_num']['rec_str'] is not None and result_dict['cntr_num']['rec_str'] != "":
            debug_img_save(result_dict, img, cam_id, task)
            t_process.rec_res['container_code'] = {
                'state': 1,
                'confident': result_dict['cntr_num']['rec_score'][0] if isinstance(result_dict['cntr_num']['det_box'], list) \
                            else result_dict['cntr_num']['rec_score'],
                'result': result_dict['cntr_num']['rec_str'],
                'images': {
                    'image': '', 
                    'datetime': int(time.time() * 1000)
                }
            }
            if t_process.compare_rec_res('container_code'):
                image_p, time_stamp = t_process.image_process._save_ocr_img(img, result_dict, "truck_ocr_node", cam_id)
                t_process.rec_res['container_code']['images'] = {
                    'image': image_p,
                    'datetime': time_stamp
                }
                
                if t_process.output_queue.qsize() > 2:
                    t_process.output_queue.get(timeout=0.1)
                t_process.output_queue.put((cam_id, t_process.rec_res), timeout=0.1)
        
        else:
            t_process.rec_res['container_code'] = {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images': {
                    'image': '',
                    'datetime': 0
                }
            }
            # TODO 逐字符
            pass
        
        if result_dict['iso']['rec_str'] is not None or result_dict['iso']['rec_str'] != "":
            t_process.rec_res['container_iso'] = {
                'state': 1,
                'confident': result_dict['iso']['rec_score'],
                'result': result_dict['iso']['rec_str'],
                'images': {
                    'image': '',
                    'datetime': int(time.time() * 1000)
                }
            }
            if t_process.compare_rec_res('container_iso'):
                image_p, time_stamp = t_process.image_process._save_ocr_img(img, result_dict, "truck_ocr", cam_id)
                t_process.rec_res['container_iso']['images'] = {
                    'image': image_p,
                    'datetime': time_stamp
                }
                if t_process.output_queue.qsize() > 2:
                    t_process.output_queue.get(timeout=0.1)
                # 一个要更新把所有都传进去 or 只更新需要更新的，
                t_process.output_queue.put((cam_id, t_process.rec_res), timeout=0.1)
        
        else:
            t_process.rec_res['container_iso'] = {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images': {
                    'image': '',
                    'datetime': int(time.time() * 1000)
                }
            }

    for i in range(4):
        res_item = t_node.res_queue_list[i].get()
        print(i, time.time(), res_item)
if __name__ == '__main__':
    test()