LOG_DIR = "./log"
RESULT_DIR = "./result"

DEUBG = True

# --------------------------------------------------
YOLO_DEVICE = "cuda:1"

# YOLO_DEVICE = "-1"
YOLO_CLASSES = ['car', 'container', 'fence', 'garbage', 'ladder', 'person', 'rtg', 'traffic_cones', 'truck'] # notice to be int ['door', 'nodoor']

import os
from ament_index_python import get_package_share_directory
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
# YOLO_NET_CONF = os.path.join(CURRENT_DIR, 'yolov5s.yaml')

YOLO_WEIGHT_PATH = os.path.join(get_package_share_directory('algorithms_package'), 
                                'weights', 'gantry_collision_v11s.pt')

# YOLO_WEIGHT_PATH = '/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/person_lowview_v8s.pt'
YOLO_INFER_SIZE = (640, 640)
YOLO_PADDING_COLOR = (114, 114, 114)
YOLO_THRESHOLD_CONF = 0.6                # 置信度的过滤值
YOLO_THRESHOLD_IOU = 0.5
YOLO_INFER_HALF = True # use FP16 half-precision inference
YOLO_INFER_DNN = False # use OpenCV DNN for ONNX inference
