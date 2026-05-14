import cv2
import torch
import numpy as np
import sys
from pathlib import Path
import os

FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.general import non_max_suppression, check_img_size, scale_boxes      # scale_coords
from utils.augmentations import letterbox
from utils.torch_utils import select_device


class YOLOv5Detector:
    def __init__(self, weights='yolov5s.pt', device='', imgsz=640, fp16=False):
        """
        初始化检测器
        :param weights: 模型权重路径
        :param device: 推理设备 (cuda/cpu)
        :param imgsz: 输入图像尺寸
        :param fp16: 是否启用半精度推理
        """
        # 设备选择与模型初始化
        self.device = select_device(device)
        self.model = DetectMultiBackend(weights, device=self.device, fp16=fp16)
        self.model.eval()  # 设置为推理模式
        # 模型参数解析
        self.stride = self.model.stride
        self.names = self.model.names
        self.imgsz = check_img_size(imgsz, s=self.stride)
        # 预热模型
        self.model.warmup(imgsz=(1, 3, self.imgsz, self.imgsz))


    def preprocess(self, image):
        """
        图像预处理
        :param image: 输入图像 (BGR格式)
        :return: 预处理后的张量
        """
        # 自动调整大小+填充 (letterbox)
        img = letterbox(image, self.imgsz, stride=self.stride, auto=True)[0]
        
        # 转换通道顺序 BGR -> RGB
        img = img[:, :, ::-1].transpose(2, 0, 1)  # HWC to CHW
        img = np.ascontiguousarray(img)
        
        # 转换为Tensor并归一化
        img = torch.from_numpy(img).to(self.device)
        img = img.half() if self.model.fp16 else img.float()
        img /= 255.0  # 归一化到 [0,1]
        if img.ndimension() == 3:
            img = img.unsqueeze(0)  # 添加batch维度
            
        return img


    def inference(self, img, conf_thres=0.25, iou_thres=0.45, max_det=1000):
        """
        单张图像推理
        :param img: 输入图像 (BGR numpy数组)
        :return: 结构化检测结果列表
        """
        # 预处理
        img1 = self.preprocess(img)
        # 模型推理
        with torch.no_grad():
            pred = self.model(img1)[0]
        # NMS后处理
        pred = non_max_suppression(pred, conf_thres, iou_thres, max_det=max_det)
        # Process detections
        results = []
        for i, det in enumerate(pred):  # detections per image
            result = []
            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_boxes(img1.shape[2:], det[:, :4], img.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    cls = int(cls)  # integer class
                    conf = conf.item()
                    x1, y1, x2, y2 = xyxy[0].item(), xyxy[1].item(), xyxy[2].item(), xyxy[3].item()
                    class_name = self.names[cls]
                    result.append([x1, y1, x2, y2, cls, conf])
            results.append(result)
        return results


    def inference_ByteTrack(self, img, conf_thres=0.25, iou_thres=0.45, max_det=1000):
        """
        单张图像推理并更新追踪器(BoxMOT)
        :param img: 输入图像 (BGR numpy数组)
        :return: ByteTrack 产生的 tracks
        """
        # 1. 预处理
        img1 = self.preprocess(img)
        
        # 2. 模型推理
        with torch.no_grad():
            pred = self.model(img1)[0]
        
        # 3. NMS 后处理
        # pred 的形状通常为 [batch, num_boxes, 6] (x1, y1, x2, y2, conf, cls)
        pred = non_max_suppression(pred, conf_thres, iou_thres, max_det=max_det)
        
        # 4. 格式化检测结果 (Detections)
        det = pred[0]  # 取第一张图的结果
        if len(det):
            # 将坐标缩放到原图尺寸
            det[:, :4] = scale_boxes(img1.shape[2:], det[:, :4], img.shape).round()
            # 转换为 NumPy 格式供 ByteTrack 使用
            # dets 形状为: [N, 6] -> (x1, y1, x2, y2, score, class)
            dets = det.cpu().numpy()
        else:
            # 如果没有检测到目标，创建一个空的数组确保 tracker 不报错
            dets = np.empty((0, 6))
        
        # # 5. 调用 ByteTrack 更新
        # # 注意：ByteTrack 的 update 通常接收 (dets, img_info, img_size)
        # tracks = tracker.update(dets, img)

        return dets

def save_img(img, x1, y1, x2, y2, score, path):
    import os
    os.makedirs(path, exist_ok=True)
    save_path = path + str(time.time()) + '.jpg'
    content = 'person: ' + f'{score:.3f}'
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), thickness=2)
    cv2.putText(img, content, (int((x1 + x2) / 2), int((y1 + y2) / 2)), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255),
                thickness=2)
    cv2.imwrite(save_path, img)

if __name__ == "__main__":
    from tqdm import tqdm
    import glob
    
    # weights = '/home/wxx/workspace/HIT/person_detect/weights/dacheFzhuang.pt'
    # dacheFzhuang.pt：类似平视角度，8个类别标签, CLASSES = ['person', 'qc', 'truck', 'barrier', 'ebox', 'wall', 'zhalan', 'floor' ]
    weights = '/home/wxx/workspace/HIT/yolov5-7.0/self/ceshi/Fdiaoqi_1203.pt'
    # weights = '/home/data/wxx_data/dachefangzhuang/weights/1119/exp/weights/best.pt'
    
    
    image_dir = '/home/wxx/workspace/HIT/yolov5-7.0/self/ceshi/Fdiaoqi_images'
    save_root = '/home/wxx/workspace/HIT/yolov5-7.0/self/ceshi/Fdiaoqi_images_res'

    save_image_dir = save_root + '/images'
    save_txt_dir = save_root + '/txt'
    os.makedirs(save_image_dir, exist_ok=True)
    os.makedirs(save_txt_dir, exist_ok=True)
    img_list = glob.glob(image_dir + '/*.jpeg')
    color_list = [(0,0,255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
    # 初始化检测器
    detector = YOLOv5Detector(weights=weights, imgsz=640)

    for img_path in tqdm(img_list):
        base_name = os.path.basename(img_path)
        save_img_path = os.path.join(save_image_dir, base_name)
        save_txt_path = os.path.join(save_txt_dir, base_name.replace("jpg", "txt"))
        img = cv2.imread(img_path)
        img1 = img.copy()
        H = img.shape[0]
        W = img.shape[1]
        pred = detector.inference(img, conf_thres=0.4, iou_thres=0.45)
        # Process detections
        txt_file = open(save_txt_path, "w")
        if len(pred[0]):
            for res in pred[0]:
                x1, y1, x2, y2, cls, conf = res
                class_name = detector.names[cls]
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                # 识别结果写入txt文件
                pred_list = [cls, x1, y1, x2, y2, conf]
                txt_file.write(' '.join([str(a) for a in pred_list]) + "\n")
                # 可视化
                # content = class_name + ':' + f'{conf:.3f}'
                # cv2.rectangle(img1, (x1, y1), (x2, y2), color_list[cls], thickness=2)
                # cv2.putText(img1, content, (x1, y1 - 4), cv2.FONT_HERSHEY_COMPLEX, 0.7, color_list[cls], thickness=2)

                # if class_name == 'outside_guide':
                xo = int((x1+x2)/2)
                yo = int((y1+y2)/2)
                content = class_name + ':' + str(yo)
                cv2.rectangle(img1, (x1, y1), (x2, y2), color_list[cls], thickness=2)
                cv2.putText(img1, content, (xo, yo), cv2.FONT_HERSHEY_COMPLEX, 0.7, color_list[cls], thickness=2)

        cv2.imwrite(save_img_path, img1)
        txt_file.close()

# nohup python /home/wxx/workspace/yolov5-7.0/self/detect_pred_2.py > /home/public210/Public/3_wxx_workspace/HIT/txt/detect_pred.txt 2>&1 &