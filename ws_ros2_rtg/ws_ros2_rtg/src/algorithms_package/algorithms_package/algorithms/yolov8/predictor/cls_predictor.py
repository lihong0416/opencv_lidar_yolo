import torch
from ultralytics import YOLO
from ultralytics.utils import ThreadingLocked

class YOLOv8Classify(object):
    
    @classmethod
    def from_config(cls, config):
        device = torch.device(config.YOLO_DEVICE)
        # device= config.YOLO_DEVICE
        weight_path = config.YOLO_WEIGHT_PATH
        # classes = config.YOLO_CLASSES
        # dnn = config.YOLO_INFER_DNN
        # half = config.YOLO_INFER_HALF
        return cls(weight_path, device)
    
    @ThreadingLocked()
    def __init__(self, weight_path, device="cuda:0"):
        self._device = device
        self._model = YOLO(weight_path, verbose=True)
        self.names = self._model.names
        # 设置模型参数
        # self._model.overrides['conf'] = 0.6
        self._model.overrides['device'] = device
        self._model.overrides['half'] = True
        self._model.overrides['verbose'] = True
        
        # warm up
        for _ in range(5):
            imgsz=(1, 3, 224, 224)
            im = torch.rand(*imgsz, dtype= torch.float, device= self._device)
            # self._model.predict(im, device=self._device, show=False, save=False, verbose=False)
            self._model.predict(source=im, device=self._device, verbose=False)

    @ThreadingLocked()
    def infer(self, source):
        results = self._model.predict(source=source, device=self._device, verbose=False)
        return results