LOG_DIR = "./log"
RESULT_DIR = "./result"
# --------------------------------------------------
YOLO_DEVICE = "cuda:1"
YOLO_CLASSES = ['target', 'corner'] 

import os
from ament_index_python import get_package_share_directory

# ----------------------------------------
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
YOLO_NET_CONF = os.path.join(CURRENT_DIR, 'yolov5s.yaml')
# 使用指定的模型路径
YOLO_WEIGHT_PATH = os.path.join(get_package_share_directory('algorithms_package'), 
                                'weights', 'fyadaoban_det_v5s.pt')
YOLO_INFER_SIZE = (640, 640)
YOLO_PADDING_COLOR = (114, 114, 114)
YOLO_THRESHOLD_CONF = 0.5             # 提高置信度阈值，减少检测目标数量
YOLO_THRESHOLD_IOU = 0.6              # 提高IoU阈值，减少NMS计算复杂度
YOLO_INFER_HALF = True # use FP16 half-precision inference
YOLO_INFER_DNN = False # use OpenCV DNN for ONNX inference
