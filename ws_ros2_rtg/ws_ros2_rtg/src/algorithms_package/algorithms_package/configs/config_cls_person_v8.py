import os
from ament_index_python import get_package_share_directory

# 日志和结果目录
LOG_DIR = "./log"
RESULT_DIR = "./result"

# 模型配置
YOLO_DEVICE = "cuda:1"
YOLO_CLASSES = ['cone', 'person']  # 根据同事提供的类别列表

# 模型路径配置
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
# YOLO_NET_CONF = os.path.join(CURRENT_DIR, 'yolov5s.yaml')
YOLO_WEIGHT_PATH = os.path.join(
    get_package_share_directory('algorithms_package'), 
    'weights', 
    'person_classify_v8s.pt'  # 分类模型文件
)

# # 推理配置
# YOLO_INFER_SIZE = (224, 224)
# YOLO_PADDING_COLOR = (114, 114, 114)
# YOLO_THRESHOLD_CONF = 0.7  # 分类置信度阈值
# YOLO_THRESHOLD_IOU = 0.5
# YOLO_INFER_HALF = True  # 使用FP16半精度推理
# YOLO_INFER_DNN = False  # 不使用OpenCV DNN进行ONNX推理
