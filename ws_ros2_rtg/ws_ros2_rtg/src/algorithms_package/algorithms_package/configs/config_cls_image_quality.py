import os
from ament_index_python import get_package_share_directory

# 日志和结果目录
LOG_DIR = "./log"
RESULT_DIR = "./log"

# 模型配置
YOLO_DEVICE = "cuda:1"
YOLO_CLASSES = ['no', 'yes']  # 0=异常图像, 1=正常图像

# 模型路径配置
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
YOLO_NET_CONF = os.path.join(CURRENT_DIR, 'yolov5s.yaml')
YOLO_WEIGHT_PATH = os.path.join(
    get_package_share_directory('algorithms_package'), 
    'weights', 
    'use_classify_0911.pt'
)

# 推理配置
YOLO_INFER_SIZE = (224, 224)
YOLO_INFER_HALF = False
YOLO_INFER_DNN = False  # 不使用OpenCV DNN进行ONNX推理
