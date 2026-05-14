import cv2
import numpy as np
import sys
from pathlib import Path
import os
import time
import math
from collections import defaultdict
import importlib

from detect_pred_2 import YOLOv5Detector
from sort import *


def get_camera_info(rtg, camera): 
    id_dict = {'C1': '12', 'C2': '13', 'C3': '14',
               'C4': '15', 'C5': '16', 'C6': '17', 'C7': '18',
               'C8': '19', 'C9': '20',
               'C10': '21', 'C11': '22', 'C12': '23', 'C13': '24',
               'C14': '25', 'C15': '26', 'C16': '27', 'C17': '28',
               'C18': '29', 'C19': '30', 'C20': '31', 'C21': '32',
               'C22': '38', 'C23': '39'}
    camera_id = id_dict[camera]
    sys.path.append("/home/dnt/ceshi/yolov5-7.0/self")
    module_name = 'camera_config.' + rtg + '_camera_config'
    module = importlib.import_module(module_name)
    cam_matrix, dist_coeffs = module.CAMERA_INFO[camera_id]['matrix'], module.CAMERA_INFO[camera_id]['dist_coeffs']
    return cam_matrix, dist_coeffs


def rectify_img(img, rtg, camera):
    cam_list = ['C4', 'C5', 'C6', 'C7', 'C22']
    h, w = img.shape[:2]
    cam_matrix, dist_coeffs = get_camera_info(rtg, camera)
    if camera == 'C13':
        # 计算新的相机矩阵
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(cam_matrix, dist_coeffs, (w, h), 0.5, centerPrincipalPoint=False)
        # 计算畸变校正映射
        map1, map2 = cv2.initUndistortRectifyMap(cam_matrix, dist_coeffs, None, new_camera_matrix, (w, h), cv2.CV_16SC2)
        # 应用校正映射
        return cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)

    if camera not in cam_list:
        return cv2.undistort(img, cam_matrix, dist_coeffs)
    else:
        if camera == 'C22':
            new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(cam_matrix, dist_coeffs, (w, h), alpha=1, centerPrincipalPoint=True)
            undistorted = cv2.undistort(img, cam_matrix, dist_coeffs, None, new_camera_matrix)
            return undistorted[335:1860, 200:3730]
        else:
            # img = cv2.resize(img, (800, 450))
            undistorted_img = cv2.undistort(img, cam_matrix, dist_coeffs)
            # return cv2.resize(undistorted_img, (1920, 1080))
            return undistorted_img


def padding(img):
    h = img.shape[0]
    w = img.shape[1]
    # 定义 padding 的大小（像素）
    top_padding = 50
    bottom_padding = 100
    left_padding = 0
    right_padding = 0
    # 调用函数添加边框
    # BORDER_CONSTANT 表示使用常数颜色填充
    padded_image = cv2.copyMakeBorder(
        img,
        top_padding,
        bottom_padding,
        left_padding,
        right_padding,
        borderType=cv2.BORDER_CONSTANT,
        value=[128, 128, 128]  # 设置颜色
    )
    padded_image = cv2.resize(padded_image, (w, h))
    return padded_image


def write_txt(track_history, output_video):
    txt_path = output_video.replace('.mp4', '.txt')
    txt_file = open(txt_path, 'w')
    for id, value in track_history.items():
        x0, y0, _, _, _ = value[0]
        x1, y1, _, y_min, y_max = value[-1]
        line = f"{id}: start:({x0}, {y0}) end:({x1}, {y1}) y:({y_min}, {y_max})" + '\n'
        txt_file.write(line)
    txt_file.close()


def detect_frame(img, detector, sort_tracker, color_list, track_history, rtg, video_path):
    # img0 = undistorted_img
    img0 = img.copy()
    # img0 = padding(img0)
    video_name = os.path.basename(video_path)
    camera = video_name.split('_')[0]
    img0 = rectify_img(img0, rtg, camera)
    # x1_crop = 800
    # x2_crop = 1700
    # y1_crop = 0
    # y2_crop = 800
    # img0 = img0[y1_crop:y2_crop, x1_crop:x2_crop]

    dets_to_sort = np.empty((0,6))
    
    # 执行推理
    # pred = detector.inference(img0, conf_thres=0.25, iou_thres=0.45)
    pred = detector.inference(img0, conf_thres=0.4, iou_thres=0.45)
    # Process detections
    if len(pred[0]):
        for res in pred[0]:
            x1, y1, x2, y2, cls, conf = res
            class_name = detector.names[cls]
            # x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            dets_to_sort = np.vstack((dets_to_sort, np.array([x1, y1, x2, y2, conf, cls], dtype=np.float64)))

    # 目标追踪部分
    tracked_dets = sort_tracker.update(dets_to_sort)
    if len(tracked_dets) > 0:
        bbox_xyxy = tracked_dets[:,:4]
        identities = tracked_dets[:, 8]
        categories = tracked_dets[:, 4]
        for i in range(len(tracked_dets)):
            x1, y1, x2, y2 = bbox_xyxy[i]
            class_id = int(categories[i])
            track_id = int(identities[i])
            class_name =  detector.names[class_id]
            xo = (x1+x2)/2
            yo = (y1+y2)/2

            if track_id not in track_history:
                dis, y_min, y_max = 0, 3000, 0
            else:
                x0, y0, _, _, _ = track_history[track_id][0]
                _, _, _, y_min, y_max = track_history[track_id][-1]
                # dis = math.sqrt((x - xo) ** 2 + (y - yo) ** 2)
                # dis = abs(y - yo)
                dis = y0 - yo
                if yo > y_max:
                    y_max = yo
                if yo < y_min:
                    y_min = yo
            track_history[track_id].append(list(map(int, [xo, yo, dis, y_min, y_max])))

            content1 = f"{class_name} ID:{track_id} dis:{dis:.2f}"
            content2 = f"y: [{y_min:.2f}, {y_max:.2f}]"
            cv2.rectangle(img0, (int(x1), int(y1)), (int(x2), int(y2)), color_list[class_id], thickness=2)
            cv2.putText(img0, content1, (int(xo), int(yo-12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_list[class_id], thickness=2)
            cv2.putText(img0, content2, (int(xo), int(yo+12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_list[class_id], thickness=2)

    # img[y1_crop:y2_crop, x1_crop:x2_crop] = img0
    # return img
    return img0


def detect_video(detector, color_list, video_path, output_video, rtg):
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error opening video file")
        exit()
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 编码格式
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    # 设置帧间隔参数
    frame_interval = 2
    # 初始化帧计数器
    frame_count = 0
    processed_frames = 0

    # 存储跟踪对象的历史位置
    track_history = defaultdict(lambda: [])
    # 初始化自定义跟踪器
    sort_tracker = Sort(max_age=5, min_hits=2, iou_threshold=0.2)
    # 可选, 重置跟踪器ID计数器，确保每个视频从0开始
    sort_tracker.reset_counter()

    # 逐帧处理视频（带帧间隔）
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break  # 视频结束
        frame_count += 1

        # 每隔frame_interval帧处理一次
        if frame_count % frame_interval == 0:
            # 检测并绘制结果
            annotated_frame = detect_frame(frame, detector, sort_tracker, color_list, track_history, rtg, video_path)
            # 写入输出视频
            out.write(annotated_frame)
            processed_frames += 1
        # else:
        #     out.write(frame)
        print(f"处理进度: {frame_count}/{total_frames} ({frame_count / total_frames:.1%})", end='\r')

    # 8. 释放资源
    cap.release()
    out.release()
    # cv2.destroyAllWindows()
    print(f"处理完成! 输出视频已保存至: {output_video}")
    write_txt(track_history, output_video)

    
# CUDA_VISIBLE_DEVICES=0
# nohup python /home/wxx/workspace/HIT/yolov5-7.0/self/detect_pred_video.py > /home/wxx/workspace/HIT/yolov5-7.0/self/txt/videos0915_fushi0909_v5s.txt 2>&1 &
if __name__ == "__main__":
    start_time = time.time()

    color_list = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255), (255, 255, 0),
            (127, 0, 0), (0, 127, 0), (0, 0, 127), (0, 127, 127), (127, 0, 127), (127, 127, 0)]
    model_path = '/home/dnt/ceshi/weights/Fdiaoqi_1203.pt'
    detector = YOLOv5Detector(weights=model_path, imgsz=640)

    # rtg = '653'
    # video_path = '/home/dnt/ceshi/data/Fdiaoqi/0128_1_653/C14_20260114_140240_20260114_140253.mp4'
    # output_dir = '/home/dnt/ceshi/res/'
    # output_video = os.path.join(output_dir, 'C14_20260114_140240_20260114_140253.mp4')
    # os.makedirs(output_dir, exist_ok=True)
    # detect_video(detector, color_list, video_path, output_video, rtg)

    rtg = '653'
    input_dir = '/home/dnt/ceshi/data/Fdiaoqi/0128_2_653'
    output_dir = '/home/dnt/ceshi/res/0128_2_653'
    os.makedirs(output_dir, exist_ok=True)
    for item in os.listdir(input_dir):
        if item.endswith('.dav') or item.endswith('.mp4'):
            video_path = os.path.join(input_dir, item)
            if item.endswith('.mp4'):
                output_video = os.path.join(output_dir, item)
            else:
                output_video = os.path.join(output_dir, item.replace('.dav', '.mp4'))
            detect_video(detector, color_list, video_path, output_video, rtg)

    
    print(f'\nExecution time: {time.time() - start_time:.4f}s')


    
    
    

