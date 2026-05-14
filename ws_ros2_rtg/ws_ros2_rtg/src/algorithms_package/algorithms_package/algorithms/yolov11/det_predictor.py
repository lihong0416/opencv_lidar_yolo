import torch
from ultralytics import YOLO
from ultralytics.utils import ThreadingLocked
from ultralytics.engine.results import Results

class YOLOv11Det(object):
    
    @classmethod
    def from_config(cls, config):
        device = torch.device(config.YOLO_DEVICE)
        # device= config.YOLO_DEVICE
        net_conf = config.YOLO_THRESHOLD_CONF
        weight_path = config.YOLO_WEIGHT_PATH
        # classes = config.YOLO_CLASSES
        # dnn = config.YOLO_INFER_DNN
        # half = config.YOLO_INFER_HALF
        return cls(weight_path, net_conf, device)
    
    @ThreadingLocked()
    def __init__(self, weight_path, net_conf=0.6, device="cuda:0"):
        self._device = device
        self._confidence = net_conf
        self._model = YOLO(weight_path, verbose=True)
        # 设置模型参数
        self._model.overrides['conf'] = 0.6
        self._model.overrides['device'] = device
        self._model.overrides['half'] = True
        self._model.overrides['verbose'] = True
        
        # warm up
        for _ in range(5):
            imgsz=(1, 3, 640, 640)
            im = torch.rand(*imgsz, dtype= torch.float, device= self._device)
            self._model.predict(im, device=self._device, show=False, save=False, verbose=False)
 
    @ThreadingLocked()
    def infer(self, source):
        results = self._model.predict(source, device=self._device, 
                                      show=False, save=False, verbose=False,
                                      conf=self._confidence)
        return results

    def convert_detections(self, results, conf_threshold=0.0):
        """
        将YOLOv11的检测结果转换为指定格式的数组
        :param results: ultralytics的Results对象列表（模型推理返回的结果）
        :param conf_threshold: 置信度阈值，低于该值的结果会被过滤（默认0.0，保留所有）
        :return: 嵌套列表，外层对应批量图片的索引，内层是每张图的检测结果，格式为：
                [[(class_id, class_name, score, p1p2, oxywh), ...], ...]
        """
        # 初始化最终结果列表
        converted_results = []
        
        # 遍历每一张图片的检测结果
        for result in results:
            img_detections = []
            # 检查是否有检测框（无框则跳过）
            if result.boxes is None:
                converted_results.append(img_detections)
                continue
            
            # 遍历当前图片的所有检测框
            for box in result.boxes:
                # 1. 提取置信度并过滤低置信度结果
                score = box.conf.cpu().item()  # 转到CPU并转为浮点数
                if score < conf_threshold:
                    continue
                
                # 2. 提取类别ID和类别名称
                class_id = int(box.cls.cpu().item())  # 类别ID（整数）
                class_name = result.names[class_id]    # 类别名称（从结果中获取，无需依赖模型）
                
                # 3. 提取xyxy坐标（p1p2）：左上角(x1,y1) + 右下角(x2,y2)
                xyxy = box.xyxy.cpu().numpy().squeeze()  # 去除多余维度
                p1p2 = tuple(int(x) for x in xyxy)  # 保留2位小数，转元组
                
                # 4. 提取xywh坐标（oxywh）：中心(x,y) + 宽高(w,h)
                xywh = box.xywh.cpu().numpy().squeeze()  # 去除多余维度
                oxywh = tuple(int(x) for x in xywh)  # 保留2位小数，转元组
                
                # 5. 组装当前框的结果并添加
                img_detections.append((class_id, class_name, score, p1p2, oxywh))
            
            # 将当前图片的结果添加到最终列表
            converted_results.append(img_detections)
    
        return converted_results