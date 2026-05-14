import os
from ament_index_python import get_package_share_directory

# 日志和结果目录
LOG_DIR = "./log"
RESULT_DIR = "./result"

# 俯视角相机列表
OVERHEAD_CAMERAS = ['C1', 'C2', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']

# 模型配置
YOLO_DEVICE = "cuda:1"
YOLO_CLASSES = ['person', 'traffic_cones', 'other']  
# 模型路径配置
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
# YOLO_NET_CONF = os.path.join(CURRENT_DIR, 'yolov5s.yaml')
YOLO_WEIGHT_PATH = os.path.join(
    get_package_share_directory('algorithms_package'), 
    'weights', 
    'person_highview_v8s.pt'  # 俯视角人员检测模型
)

# 推理配置
YOLO_INFER_SIZE = (640, 640)
YOLO_PADDING_COLOR = (114, 114, 114)
YOLO_THRESHOLD_CONF = 0.4  # 检测置信度阈值
YOLO_THRESHOLD_IOU = 0.5   # NMS IoU阈值
YOLO_INFER_HALF = True  # 使用FP16半精度推理
YOLO_INFER_DNN = False  # 不使用OpenCV DNN进行ONNX推理
