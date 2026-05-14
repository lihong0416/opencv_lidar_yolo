import torch
from ultralytics import YOLO
from ultralytics.utils import ThreadingLocked

class YOLOv8Track(object):
    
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
        self.names = self._model.names
        # 设置模型参数
        self._model.overrides['conf'] = 0.25
        self._model.overrides['device'] = device
        self._model.overrides['half'] = True
        self._model.overrides['verbose'] = True
        
        # # warm up
        for _ in range(5):
            imgsz=(1, 3, 640, 640)
            im = torch.rand(*imgsz, dtype= torch.float, device= self._device)
            # self._model.track(im, persist=True, classes=[0, 1, 2], device=self._device, show=False, save=False, verbose=False, tracker='bytetrack.yaml')
            self._model.predict(im, device=self._device, show=False, save=False, verbose=False)

    @ThreadingLocked()
    def infer(self, source):
        # results = self._model.predict(source, device=self._device, 
        #                               show=False, save=False, verbose=False,
        #                               conf=self._confidence)
        results = self._model.track(source, persist=True, classes=[0, 1, 2], conf=self._confidence, device=self._device, show=False, save=False, verbose=False, tracker='bytetrack.yaml')
        return results