import os

# ----------------------------------------
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
LOG_DIR = "./log"
RESULT_DIR = "./result"

# --------------------------------------------------
YOLO_DEVICE = "cuda:1"
# 车板：car_board;后导板：rear_locks;
# 前抓手：forerunner；中锁：locks；前导板：front_locks；
# 车头：car_front;
# 20尺短箱：20_cntr，
# 40or45尺长箱：huge_cntr;
# 整车：car；外集卡导板：outside_car_board;
# 外集卡锁孔：outside_locks，
YOLO_CLASSES = YOLO_CLASSES = ['20_cntr', 'car', 'car_board', 'car_front', 'forerunner', 
                               'front_locks', 'huge_cntr', 'locks', 'outside_car_board', 
                               'outside_locks', 'rear_locks', 'lock_button']
import os
from ament_index_python import get_package_share_directory
YOLO_NET_CONF = os.path.join(CURRENT_DIR, 'yolov5s.yaml')
YOLO_WEIGHT_PATH = os.path.join(get_package_share_directory('algorithms_package'), 
                                'weights', 'truck_detect_C22_1219.pt')
YOLO_INFER_SIZE = (640, 640)
YOLO_PADDING_COLOR = (114, 114, 114)
YOLO_THRESHOLD_CONF = 0.2               # 置信度的过滤值
YOLO_THRESHOLD_IOU = 0.5
YOLO_INFER_HALF = False # use FP16 half-precision inference
YOLO_INFER_DNN = False # use OpenCV DNN for ONNX inference