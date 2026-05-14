
from algorithms_package.algorithms.yolov5.yolo_utils.torch_utils import select_device
from algorithms_package.algorithms.yolov5.yolo_utils.general import check_img_size
from algorithms_package.algorithms.yolov5.yolo_utils.augmentations import classify_transforms

from algorithms_package.algorithms.yolov5.models.common import DetectMultiBackend
from torch.nn.functional import softmax
import torch

class YOLOv5Classifier(object):
    
    @classmethod
    def from_config(cls, config):
        # 动态设置utils路径，解决模型文件中的导入问题
        import sys
        import os
        
        # 获取yolo_utils目录的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        yolo_utils_path = os.path.join(current_dir, '..', 'yolo_utils')
        yolo_utils_path = os.path.abspath(yolo_utils_path)
        
        # 创建utils模块的临时映射
        if yolo_utils_path not in sys.path:
            sys.path.insert(0, yolo_utils_path)
        
        # 动态创建utils模块映射
        import importlib.util
        import types
        
        # 如果utils模块不存在，创建一个指向yolo_utils的映射
        if 'utils' not in sys.modules:
            utils_spec = importlib.util.spec_from_file_location(
                "utils", 
                os.path.join(yolo_utils_path, "__init__.py")
            )
            if utils_spec and utils_spec.loader:
                utils_module = importlib.util.module_from_spec(utils_spec)
                sys.modules['utils'] = utils_module
                utils_spec.loader.exec_module(utils_module)
        
        try:
            weight_path = config.YOLO_WEIGHT_PATH
            infer_size = config.YOLO_INFER_SIZE
            device = torch.device(config.YOLO_DEVICE)
            dnn = config.YOLO_INFER_DNN
            half = config.YOLO_INFER_HALF
            classes = config.YOLO_CLASSES
            return cls(weight_path, infer_size, device, dnn, half, classes)
        finally:
            # 注意：这里不清理路径，因为模型加载过程中可能还需要
            pass

    def __init__(self, weight_path, infer_size, device, dnn, half, classes):
        self._half = half
        self._classes = classes
        self._device = select_device(device) 
        
        # 创建模型（utils路径已在from_config中设置）
        self._model = DetectMultiBackend(weights= weight_path, device=self._device, \
                                         dnn= dnn, data= None, fp16= half)
        stride, names, pt = self._model.stride, self._model.names, self._model.pt
        self._names = names
        # 确保infer_size是整数或元组
        if isinstance(infer_size, (int, float)):
            infer_size = (int(infer_size), int(infer_size))
        # 使用默认stride值，避免类型转换问题
        self._infer_size = check_img_size(infer_size, s=32)  # check image size
        bs = 1  # batch_size
        # 确保_infer_size是元组
        if isinstance(self._infer_size, int):
            self._infer_size = (self._infer_size, self._infer_size)
        self._model.warmup(imgsz=(1 if pt else bs, 3, *self._infer_size)) 
        self._transforms = classify_transforms(self._infer_size[0])

    def __call__(self, *args, **kwargs):
        return self.infer(*args, **kwargs)

    def infer(self, image_list: list, *args, **kwargs):
        # 处理空图像列表
        if not image_list or len(image_list) == 0:
            return []
        
        batch, batch_image_size = self._preprocess(image_list)
        batch_output = self._model(batch)
        
        # 处理YOLOv8模型返回列表的情况
        if isinstance(batch_output, list):
            # YOLOv8模型返回列表，取第一个元素
            batch_output = batch_output[0]
        
        batch_pred = softmax(batch_output, dim=1)  # probabilities

        return self._postprocess(batch_pred, batch.shape[-2:], batch_image_size)

    def get_class_name(self, class_id):
        return self._classes[class_id]
    
    def _preprocess(self, image_list: list) -> tuple:
        batch_image_tensors = []
        batch_image_size = []
        for image in image_list:
            image_shape = image.shape[:2]   
            batch_image_size.append(image_shape) 
            image_tensor = self._transforms(image)
            image_tensor = torch.Tensor(image_tensor).to(self._device)
            image_tensor = image_tensor.half() if self._model.fp16 else image_tensor.float()  # uint8 to fp16/32
            image_unsqueezed = image_tensor.unsqueeze(0)
            batch_image_tensors.append(image_unsqueezed)
        batch = torch.cat(batch_image_tensors, 0)
        return batch, batch_image_size      

    def _postprocess(self, batch_pred, input_image_shape, batch_image_size):
        results = []
        for idx, (pred_item, image_size) in enumerate(zip(batch_pred, batch_image_size)):
            result_item = []
            if (pred_item is not None) and len(pred_item):
                top5_index = pred_item.argsort(0, descending=True)[:5].tolist()  # top 5 indices
                # for i, prob in enumerate(pred_item):  # per image
                score = round(pred_item[top5_index[0]].item(), 4)
                class_id = top5_index[0]
                class_name = self._classes[class_id]
                result_item.append((class_id, class_name, score))
            results.append(result_item)
        return results
