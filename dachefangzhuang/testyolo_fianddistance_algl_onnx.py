# -*- coding: utf-8 -*-
"""
YOLO11 ONNX 检测 + ROI 交集比例 + 单目测距

"""
import os
import importlib.util

import cv2
import numpy as np
from pathlib import Path

#from PyQt5.QtGui.QRawFont import familyName
from tqdm import tqdm
import onnxruntime as ort


# =========================================================
# 1. 运行模式
# =========================================================
# "image" / "video" / "dir"
RUN_MODE = "video"

# ONNX 模型路径：这里改成你的 .onnx
WEIGHTS = r"D:\zhenjue_pro\dachefangzhuang\model\best_0513_C18C21_mubiaojiance.onnx"

# 输入路径
IMAGE_SOURCE = r"D:\zhenjue_pro\dachefangzhuang\img_v3_02115_138dc4ec-b21c-4843-a405-e8e4c07b298g.jpg"
VIDEO_SOURCE = r"D:\zhenjue\dacefangzhuang\C18\C18_20260512_200500_20260512_204300.mp4"
DIR_SOURCE = r"D:\zhenjue\20260428fangzhuangUAT\img_video_0427\654\algl_gantry_collision_detect_package\zone2\32"

# 输出目录
SAVE_DIR = r"D:/zhenjue_pro/dachefangzhuang/output/"

# 推理参数
IMGSZ = 640
CONF_THRES = 0.55
IOU_THRES = 0.50

# True：优先使用 CUDAExecutionProvider；False：只用 CPUExecutionProvider
# 注意：想用 GPU，需要安装 onnxruntime-gpu，并且 CUDA 环境匹配
USE_GPU = True

# 显示
VIEW_IMG = False

# 只检测某些类别可写成 [0,1,2]，否则 None
CLASSES = None

# 线宽
LINE_THICKNESS = 2


# =========================================================
# 1.1 类别名称
# =========================================================
# ONNX 模型通常不一定能稳定读取 names，所以这里手动写死。
# 必须和你的训练 config.yaml 类别顺序一致。
CLASS_NAMES = {
    0: "car",
    1: "container",
    2: "fence",
    3: "garbage",
    4: "ladder",
    5: "person",
    6: "rtg",
    7: "traffic_cones",
    8: "truck",
    9: "bigtruck",
}


def preload_onnxruntime_cuda_dlls(enable_gpu=True):
    """
    Windows + pip 安装 onnxruntime-gpu[cuda,cudnn] 时，CUDA/cuDNN DLL 通常在：
        site-packages/nvidia/*/bin
    如果不预加载，容易出现：
        Error loading onnxruntime_providers_cuda.dll ... cublasLt64_*.dll missing

    这里先用 ONNXRuntime 官方提供的 preload_dlls(directory="")，
    再额外把 nvidia 包下面的 bin 目录加入 DLL 搜索路径，提高 Windows 下的稳定性。
    """
    if not enable_gpu:
        return

    try:
        ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
        print("ONNXRuntime CUDA/cuDNN DLL 预加载成功")
    except Exception as e:
        print(f"ONNXRuntime preload_dlls 预加载失败，继续尝试手动加入 DLL 路径: {e}")

    if os.name == "nt":
        nvidia_modules = [
            "nvidia.cublas",
            "nvidia.cudnn",
            "nvidia.cuda_runtime",
            "nvidia.cuda_nvrtc",
            "nvidia.cufft",
            "nvidia.curand",
            "nvidia.nvjitlink",
        ]

        added_dirs = []
        for mod_name in nvidia_modules:
            spec = importlib.util.find_spec(mod_name)
            if spec is None or not spec.submodule_search_locations:
                continue

            base_dir = Path(list(spec.submodule_search_locations)[0])
            for dll_dir in [base_dir / "bin", base_dir / "lib"]:
                if dll_dir.exists():
                    dll_dir_str = str(dll_dir)
                    try:
                        os.add_dll_directory(dll_dir_str)
                    except Exception:
                        pass
                    os.environ["PATH"] = dll_dir_str + os.pathsep + os.environ.get("PATH", "")
                    added_dirs.append(dll_dir_str)

        if added_dirs:
            print("NVIDIA DLL:OK")


# =========================================================
# 2. 功能开关
# =========================================================
# True：计算并显示 bbox 与待测区域交集面积占 bbox 面积比例
# False：不计算比例、不显示比例
ENABLE_RATIO = True

# True：计算并显示距离
# False：不计算距离、不显示距离
ENABLE_DISTANCE = True

# True：显示测距参考点
# False：不显示测距参考点
SHOW_DISTANCE_POINT = True


# =========================================================
# 3. 当前设备配置
# =========================================================
# 652 / 653 / 654 / 655
SERVER_CODE = "654"

# 29 -> C18, 30 -> C19, 31 -> C20, 32 -> C21
DEVICE_ID = 29

# 如果你想手工覆盖 ROI，就打开这个开关
USE_CUSTOM_ROI = False

# 自定义 ROI
# 注意：这里的坐标类型由 ROI_COORD_MODE 决定
CUSTOM_ROI_POINTS = [
    # (x1, y1),
    # (x2, y2),
    # (x3, y3),
    # ...
]

# ROI_CONFIGS / CUSTOM_ROI_POINTS 的坐标模式：
# "original" : 原图坐标
# "cropped"  : 裁剪后坐标
ROI_COORD_MODE = "cropped"

# 这里只是留给你参考，不做任何打印、不做任何上报逻辑
RATIO_THRESHOLD = 0.10


# =========================================================
# 4. 裁剪区域
# =========================================================
# C18: 700, 0, 2410, 1440
# bucaijian :700, 0, 2560, 1440
# C19: 150, 0, 1900, 1440
# bucaijian:0, 0, 1900, 1440
# C20: 250, 0, 1950, 1440
# bucaijian:0, 0, 1950, 1440
# C21: 680, 0, 2320, 1440
# bucaijian:680, 0, 2560, 1440

ENABLE_CROP = True

CROP_X1 = 600
CROP_Y1 = 0
CROP_X2 = 2560
CROP_Y2 = 1440


# =========================================================
# 5. 测距配置
# =========================================================
# 这个开关只控制“参考点取左边界中点还是右边界中点”
# 但距离计算一律统一按“距原图左边的像素距离”来算
EDGE_POINT_MODE = "right"   # "left" / "right"


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".mpeg", ".mpg", ".m4v"}


# =========================================================
# 6. ROI 配置
# =========================================================
ROI_CONFIGS = {
    "650": {
        29: [[128, 1356], [473, 1297], [889, 1195], [1446, 1026], [1804, 901],
             [1802, 611], [1229, 462], [584, 331], [68, 261]],
        30:[[2016, 1069], [1439, 1006], [854, 918], [314, 812], [148, 778],
            [155, 581], [851, 426], [1356, 345], [1838, 295], [2036, 284]],
        31: [[93, 1050], [717, 969], [1296, 871], [1766, 779], [1763, 551],
             [1187, 375], [684, 258], [453, 210], [56, 159]],
        32: [[1697, 1139], [1151, 1047], [433, 895], [135, 818], [140, 596],
             [533, 493], [1060, 376], [1564, 287], [1759, 265]],

    },
    "651": {
        29: [[1713, 89], [1202, 231], [609, 434], [132, 622], [121, 912], [627, 1037], [1264, 1150], [1664, 1193], [1766, 1197]],
        30: [[140, 158], [133, 346], [4, 346], [4, 1265], [314, 1264], [620, 1235],
             [1274, 1127], [1620, 1044], [1929, 951], [1926, 672], [1442, 497], [768, 300]],
        31: [[86, 1140], [470, 1102], [1351, 958], [1655, 888], [1652, 658], [1076, 495], [585, 368], [90, 271]],
        32: [[1764, 1090], [1162, 999], [547, 889], [136, 800], [145, 572], [502, 463], [927, 359], [1434, 253],
             [1788, 207], [1876, 203], [1871, 596], [1762, 600]],
    },
    "652": {
        29: [[108, 1316], [509, 1252], [895, 1165], [1350, 1036], [1713, 915], [1866, 859],
             [1873, 572], [1523, 471], [1206, 396], [813, 306], [445, 250], [84, 209]],
        30: [[1763, 1340], [1797, 262], [1332, 346], [693, 493], [217, 624], [219, 915], [835, 1121], [1401, 1271]],
        31: [[97, 1095], [802, 1024], [1251, 949], [1812, 840], [1809, 605], [877, 345], [515, 271], [87, 210]],
        32: [[1767, 1138], [1803, 250], [1443, 290], [1034, 361], [393, 507], [137, 576], [133, 804], [716, 947], [1295, 1062]],
    },

    "653": {
        29: [[199, 1249], [622, 1151], [1052, 1033], [1527, 881], [1848, 763],
             [1840, 484], [1339, 344], [702, 213], [384, 175], [90, 153]],
        30: [[1847, 1341], [1881, 251], [1651, 278], [1271, 337], [982, 394], [418, 526],
             [139, 606], [129, 888], [536, 1036], [980, 1171], [1393, 1267], [1634, 1314]],
        31: [(467, 1439), (814, 0), (1246, 0), (1454, 1439)],
        32: [(535, 0), (269, 1439), (1260, 1439), (960, 0)],
    },

    "654": {
        29: [[1786, 126], [1437, 183], [954, 301], [491, 444], [102, 580],
             [94, 878], [655, 1035], [1127, 1136], [1566, 1202], [1798, 1228]],
        30: [[177, 140], [575, 217], [1242, 389], [1693, 537], [1986, 646], [1986, 925],
             [1739, 1000], [1322, 1101], [837, 1189], [425, 1237], [140, 1246]],
        31: [[1803, 842], [1803, 614], [1060, 408], [457, 276], [145, 229], [45, 221], [86, 1109], [641, 1050], [1181, 967]],
        32: [[191, 842], [192, 609], [638, 477], [1287, 319], [1866, 220], [1914, 216], [1850, 1112], [1084, 1014], [589, 923]],
    },

    "655": {
        29: [
            [1778, 1261], [1390, 1222], [869, 1124],
            [419, 1009], [99, 915], [120, 640], [504, 511], [883, 392], [1314, 280], [1761, 191]
        ],
        30: [
            [116, 1216], [601, 1135], [1178, 998], [1600, 881], [1747, 835],
             [1733, 548], [1193, 370], [762, 253], [488, 191], [99, 131]
        ],
        31: [
            [274, 1020], [1070, 921], [1496, 855], [1827, 794], [1827, 596], [1323, 474], [880, 381], [602, 328], [211, 282]
        ],
        32: [
            [1689, 300], [1325, 338], [770, 427], [345, 519], [110, 580],
            [113, 765], [380, 824], [737, 890], [1120, 954], [1648, 1021]
        ],
    },
}


# =========================================================
# 7. ONNX 检测器
# =========================================================
class YOLOONNXDetector:
    def __init__(self, weights, imgsz=640, conf_thres=0.55, iou_thres=0.50, classes=None, use_gpu=True):
        self.weights = str(weights)
        self.imgsz = int(imgsz)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.classes = classes
        self.names = CLASS_NAMES
        self.num_classes = len(CLASS_NAMES)

        preload_onnxruntime_cuda_dlls(enable_gpu=use_gpu)

        providers = self._build_providers(use_gpu)
        print(f"ONNXRuntime 可用 Provider: {ort.get_available_providers()}")
        print(f"当前请求 Provider: {providers}")

        try:
            self.session = ort.InferenceSession(self.weights, providers=providers)
        except Exception as e:
            if use_gpu:
                print(f"CUDAExecutionProvider 初始化失败，自动切换 CPUExecutionProvider。错误信息: {e}")
                self.session = ort.InferenceSession(self.weights, providers=["CPUExecutionProvider"])
            else:
                raise

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        input_shape = self.session.get_inputs()[0].shape
        self.input_h, self.input_w = self._parse_input_hw(input_shape, self.imgsz)

        print("ONNX 模型加载成功")
        print(f"模型路径: {self.weights}")
        print(f"Provider: {self.session.get_providers()}")
        print(f"输入名: {self.input_name}")
        print(f"输出名: {self.output_names}")
        print(f"输入尺寸: {self.input_w}x{self.input_h}")

    @staticmethod
    def _build_providers(use_gpu):
        available = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    @staticmethod
    def _parse_input_hw(input_shape, default_imgsz):
        """
        input_shape 常见为 [1, 3, 640, 640]，也可能是动态维度 ['batch', 3, 'height', 'width']。
        """
        h, w = default_imgsz, default_imgsz
        if len(input_shape) == 4:
            if isinstance(input_shape[2], int) and input_shape[2] > 0:
                h = input_shape[2]
            if isinstance(input_shape[3], int) and input_shape[3] > 0:
                w = input_shape[3]
        return int(h), int(w)

    @staticmethod
    def _letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
        """
        按 YOLO 的 letterbox 方式缩放补边。
        返回：补边后的图、缩放比例、左右/上下 padding。
        """
        h0, w0 = img.shape[:2]
        new_h, new_w = new_shape

        r = min(new_w / w0, new_h / h0)
        resized_w = int(round(w0 * r))
        resized_h = int(round(h0 * r))

        dw = new_w - resized_w
        dh = new_h - resized_h
        dw /= 2
        dh /= 2

        if (w0, h0) != (resized_w, resized_h):
            img = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))

        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, r, (left, top)

    def _preprocess(self, img):
        img_lb, ratio, pad = self._letterbox(img, new_shape=(self.input_h, self.input_w))
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        blob = img_rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        blob = np.ascontiguousarray(blob)
        return blob, ratio, pad

    @staticmethod
    def _xywh_to_xyxy(xywh):
        xyxy = np.zeros_like(xywh, dtype=np.float32)
        xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
        xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
        xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
        xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0
        return xyxy

    @staticmethod
    def _scale_boxes_back(boxes, ratio, pad, orig_shape):
        """
        把 letterbox 输入图上的坐标映射回 work_img 坐标系。
        """
        if boxes.size == 0:
            return boxes

        pad_x, pad_y = pad
        boxes[:, [0, 2]] -= pad_x
        boxes[:, [1, 3]] -= pad_y
        boxes[:, :4] /= ratio

        h, w = orig_shape[:2]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
        return boxes

    def _normalize_output(self, output):
        """
        兼容：
        1) raw 输出：[1, 4+nc, 8400]
        2) raw 输出：[1, 8400, 4+nc]
        3) nms 输出：[1, n, 6]
        """
        pred = output
        if isinstance(pred, list):
            pred = pred[0]

        pred = np.asarray(pred)

        if pred.ndim == 3:
            pred = pred[0]

        if pred.ndim != 2:
            raise RuntimeError(f"暂不支持的 ONNX 输出维度: {pred.shape}")

        # 如果是 [4+nc, 8400]，需要转成 [8400, 4+nc]
        # 例如 9 类时是 [13, 8400]
        if pred.shape[0] in (4 + self.num_classes, 5 + self.num_classes, 6) and pred.shape[0] < pred.shape[1]:
            pred = pred.T

        return pred.astype(np.float32)

    def _postprocess(self, outputs, orig_shape, ratio, pad):
        pred = self._normalize_output(outputs[0])

        if pred.size == 0:
            return self._empty_result()

        dim = pred.shape[1]

        # 情况 A：export(nms=True) 可能输出 [x1, y1, x2, y2, conf, cls]
        if dim == 6 and not (dim == 4 + self.num_classes):
            boxes = pred[:, 0:4].copy()
            confs = pred[:, 4].copy()
            clss = pred[:, 5].astype(np.int32)

        # 情况 B：YOLOv8 / YOLO11 raw 输出，无 obj 分支：[cx, cy, w, h, cls0, cls1, ...]
        elif dim == 4 + self.num_classes:
            boxes = self._xywh_to_xyxy(pred[:, 0:4])
            cls_scores = pred[:, 4:]
            clss = np.argmax(cls_scores, axis=1).astype(np.int32)
            confs = np.max(cls_scores, axis=1)

        # 情况 C：部分模型输出带 obj 分支：[cx, cy, w, h, obj, cls0, cls1, ...]
        elif dim == 5 + self.num_classes:
            boxes = self._xywh_to_xyxy(pred[:, 0:4])
            obj = pred[:, 4]
            cls_scores = pred[:, 5:]
            clss = np.argmax(cls_scores, axis=1).astype(np.int32)
            confs = obj * np.max(cls_scores, axis=1)

        else:
            raise RuntimeError(
                f"ONNX 输出通道数不匹配: pred.shape={pred.shape}, "
                f"当前 CLASS_NAMES 数量={self.num_classes}。请检查 CLASS_NAMES 是否和训练类别数一致。"
            )

        # 置信度过滤
        keep = confs >= self.conf_thres

        # 类别过滤
        if self.classes is not None:
            class_keep = np.isin(clss, np.array(self.classes, dtype=np.int32))
            keep = keep & class_keep

        boxes = boxes[keep]
        confs = confs[keep]
        clss = clss[keep]

        if boxes.size == 0:
            return self._empty_result()

        # 映射回 work_img 坐标系
        boxes = self._scale_boxes_back(boxes, ratio, pad, orig_shape)

        # NMS：按类别分别做，避免不同类别互相抑制
        keep_indices = self._nms_classwise(boxes, confs, clss)

        if len(keep_indices) == 0:
            return self._empty_result()

        boxes = boxes[keep_indices]
        confs = confs[keep_indices]
        clss = clss[keep_indices]

        order = np.argsort(-confs)
        boxes = boxes[order]
        confs = confs[order]
        clss = clss[order]

        return boxes, confs, clss

    def _nms_classwise(self, boxes, confs, clss):
        keep_all = []

        for cls_id in np.unique(clss):
            idxs = np.where(clss == cls_id)[0]
            cls_boxes = boxes[idxs]
            cls_scores = confs[idxs]

            xywh_boxes = []
            for b in cls_boxes:
                x1, y1, x2, y2 = b.tolist()
                xywh_boxes.append([float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))])

            nms = cv2.dnn.NMSBoxes(
                bboxes=xywh_boxes,
                scores=cls_scores.astype(float).tolist(),
                score_threshold=self.conf_thres,
                nms_threshold=self.iou_thres,
            )

            if len(nms) > 0:
                nms = np.array(nms).reshape(-1)
                keep_all.extend(idxs[nms].tolist())

        return np.array(keep_all, dtype=np.int32)

    @staticmethod
    def _empty_result():
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    def predict(self, img):
        blob, ratio, pad = self._preprocess(img)
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        return self._postprocess(outputs, img.shape, ratio, pad)


# =========================================================
# 8. 通用工具函数
# =========================================================
def get_source():
    if RUN_MODE == "image":
        return IMAGE_SOURCE
    elif RUN_MODE == "video":
        return VIDEO_SOURCE
    elif RUN_MODE == "dir":
        return DIR_SOURCE
    else:
        raise ValueError("RUN_MODE 只能是 image / video / dir")


def list_images(folder):
    folder = Path(folder)
    files = []
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            files.append(p)
    return sorted(files)


def crop_frame(img):
    """
    裁剪图像
    """
    h, w = img.shape[:2]

    x1 = max(0, min(CROP_X1, w))
    y1 = max(0, min(CROP_Y1, h))
    x2 = max(0, min(CROP_X2, w))
    y2 = max(0, min(CROP_Y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"裁剪区域无效: ({x1}, {y1}) -> ({x2}, {y2}), 当前图像尺寸: {w}x{h}")

    return img[y1:y2, x1:x2]


def get_crop_offsets():
    if ENABLE_CROP:
        return CROP_X1, CROP_Y1
    return 0, 0


def get_raw_roi_points():
    """
    先取出原始 ROI 点，不做坐标变换
    """
    if USE_CUSTOM_ROI:
        if len(CUSTOM_ROI_POINTS) < 3:
            raise ValueError("USE_CUSTOM_ROI=True 时，CUSTOM_ROI_POINTS 至少需要 3 个点")
        return np.array(CUSTOM_ROI_POINTS, dtype=np.float32).reshape(-1, 2)

    if SERVER_CODE not in ROI_CONFIGS:
        raise ValueError(f"SERVER_CODE={SERVER_CODE} 不存在，请检查 ROI_CONFIGS")

    if DEVICE_ID not in ROI_CONFIGS[SERVER_CODE]:
        raise ValueError(f"SERVER_CODE={SERVER_CODE} 下没有 DEVICE_ID={DEVICE_ID} 的 ROI")

    return np.array(ROI_CONFIGS[SERVER_CODE][DEVICE_ID], dtype=np.float32).reshape(-1, 2)


def convert_roi_to_work_coords(roi_points):
    """
    把 ROI 点转换到“当前 work_img 坐标系”

    规则：
    1) ENABLE_CROP = False:
       - 如果 ROI 是 original 坐标，直接用
       - 如果 ROI 是 cropped 坐标，加回裁剪偏移，映射到原图

    2) ENABLE_CROP = True:
       - 如果 ROI 是 original 坐标，减去裁剪偏移，映射到裁剪图
       - 如果 ROI 是 cropped 坐标，直接用
    """
    roi = np.array(roi_points, dtype=np.float32).reshape(-1, 2)

    if ROI_COORD_MODE not in ("original", "cropped"):
        raise ValueError("ROI_COORD_MODE 只能是 'original' 或 'cropped'")

    if ENABLE_CROP:
        if ROI_COORD_MODE == "original":
            roi[:, 0] -= CROP_X1
            roi[:, 1] -= CROP_Y1
    else:
        if ROI_COORD_MODE == "cropped":
            roi[:, 0] += CROP_X1
            roi[:, 1] += CROP_Y1

    return np.round(roi).astype(np.int32)


def get_active_roi_current():
    """
    返回当前 work_img 坐标系下的 ROI polygon
    """
    raw_roi = get_raw_roi_points()
    return convert_roi_to_work_coords(raw_roi)


def draw_roi(img, roi_points):
    if roi_points is None or len(roi_points) < 3:
        return
    cv2.polylines(img, [roi_points.reshape(-1, 1, 2)], isClosed=True, color=(0, 0, 255), thickness=2)


def compute_bbox_intersection_ratio(bbox, polygon_points):
    """
    计算：
        交集面积 / 目标框面积

    bbox: (x1, y1, x2, y2)
    polygon_points: Nx2
    """
    if polygon_points is None or len(polygon_points) < 3:
        return 0.0, 0, 0

    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0, 0

    poly = np.array(polygon_points, dtype=np.int32).reshape(-1, 2)

    min_x = int(min(x1, np.min(poly[:, 0])))
    min_y = int(min(y1, np.min(poly[:, 1])))
    max_x = int(max(x2, np.max(poly[:, 0])))
    max_y = int(max(y2, np.max(poly[:, 1])))

    w = max_x - min_x + 1
    h = max_y - min_y + 1

    if w <= 0 or h <= 0:
        return 0.0, 0, 0

    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    poly_mask = np.zeros((h, w), dtype=np.uint8)

    bbox_pts = np.array([
        [x1 - min_x, y1 - min_y],
        [x2 - min_x, y1 - min_y],
        [x2 - min_x, y2 - min_y],
        [x1 - min_x, y2 - min_y],
    ], dtype=np.int32)

    poly_pts = poly.copy()
    poly_pts[:, 0] -= min_x
    poly_pts[:, 1] -= min_y

    cv2.fillPoly(bbox_mask, [bbox_pts], 1)
    cv2.fillPoly(poly_mask, [poly_pts], 1)

    bbox_area = int(np.count_nonzero(bbox_mask))

    if bbox_area <= 0:
        return 0.0, 0, 0

    intersection_mask = (bbox_mask > 0) & (poly_mask > 0)
    intersection_area = int(np.count_nonzero(intersection_mask))

    ratio = intersection_area / float(bbox_area)

    return ratio, intersection_area, bbox_area


def get_distance_ref_point(x1, y1, x2, y2):
    """
    测距参考点取法：
    - EDGE_POINT_MODE == "left"  : 取目标框左边界中点
    - EDGE_POINT_MODE == "right" : 取目标框右边界中点
    """
    cy = int(round((y1 + y2) / 2.0))

    if EDGE_POINT_MODE == "left":
        cx = int(round(x1))
    elif EDGE_POINT_MODE == "right":
        cx = int(round(x2))
    else:
        raise ValueError("EDGE_POINT_MODE 只能是 'left' 或 'right'")

    return cx, cy


def compute_distance(x, y, img_w, img_h):
    """
    统一测距公式：
    - x, y 是原图坐标系下的参考点
    - 不管参考点取左边界中点还是右边界中点，
      都统一按“距原图左边的像素距离”计算
    """
    px_from_left = x
    px = px_from_left

    a = 3.8089518490090725e-12
    b = -3.008371403533214e-08
    c = 8.783174688934613e-05
    d = -0.11681161006413587
    e = 64.54916169038749

    distance = a * px * px * px * px + b * px * px * px + c * px * px + d * px + e

    return distance, px_from_left


def draw_text_block(img, lines, x, y, color=(0, 255, 0), font_scale=0.55, thickness=2):
    """
    画多行文字背景块
    """
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    line_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    max_w = max(size[0] for size in line_sizes)
    line_h = max(size[1] for size in line_sizes)
    pad = 6
    gap = 6

    block_w = max_w + pad * 2
    block_h = len(lines) * line_h + (len(lines) - 1) * gap + pad * 2

    x = max(0, x)
    y = max(block_h + 2, y)

    pt1 = (x, y - block_h)
    pt2 = (x + block_w, y)

    cv2.rectangle(img, pt1, pt2, (0, 0, 0), -1)
    cv2.rectangle(img, pt1, pt2, color, 1)

    cur_y = y - block_h + pad + line_h
    for line in lines:
        cv2.putText(img, line, (x + pad, cur_y), font, font_scale, color, thickness, cv2.LINE_AA)
        cur_y += line_h + gap


def predict_and_annotate(model, img, roi_current):
    """
    输入原图，内部会先裁剪（如果开了），再用 ONNX 检测，再画：
    - bbox
    - class/conf
    - ratio（可开关）
    - distance（可开关）

    注意：
    roi_current 必须已经是当前 work_img 坐标系
    """
    original_h, original_w = img.shape[:2]

    if ENABLE_CROP:
        work_img = crop_frame(img)
    else:
        work_img = img.copy()

    plotted = work_img.copy()

    if ENABLE_RATIO:
        draw_roi(plotted, roi_current)

    boxes, confs, clss = model.predict(work_img)

    if boxes is None or len(boxes) == 0:
        return plotted

    names = model.names
    crop_offset_x, crop_offset_y = get_crop_offsets()

    for box, conf, cls_id in zip(boxes, confs, clss):
        x1, y1, x2, y2 = box.tolist()
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

        class_name = names.get(int(cls_id), str(cls_id))

        ratio = None
        if ENABLE_RATIO:
            ratio, intersection_area, bbox_area = compute_bbox_intersection_ratio(
                (x1, y1, x2, y2), roi_current
            )

        distance = None
        ref_x_cur, ref_y_cur = None, None

        if ENABLE_DISTANCE:
            # 1) 在当前 work_img 坐标系下，通过开关决定取左边界中点还是右边界中点
            ref_x_cur, ref_y_cur = get_distance_ref_point(x1, y1, x2, y2)

            # 2) 映射回原图坐标系
            ref_x_orig = ref_x_cur + crop_offset_x
            ref_y_orig = ref_y_cur + crop_offset_y

            # 3) 统一按“距原图左边的像素距离”计算
            distance, px_from_left = compute_distance(ref_x_orig, ref_y_orig, original_w, original_h)

        # 画框
        color = (0, 255, 0)
        cv2.rectangle(plotted, (x1, y1), (x2, y2), color, LINE_THICKNESS)

        # 画测距参考点
        if ENABLE_DISTANCE and SHOW_DISTANCE_POINT and ref_x_cur is not None and ref_y_cur is not None:
            cv2.circle(plotted, (ref_x_cur, ref_y_cur), 5, (0, 255, 255), -1)

        # 组织显示文字
        line1 = f"{class_name} {float(conf):.2f}"
        line2_parts = []

        if ENABLE_RATIO and ratio is not None:
            line2_parts.append(f"ratio:{ratio * 100:.2f}%")

        if ENABLE_DISTANCE and distance is not None:
            line2_parts.append(f"dist:{distance:.2f}m")

        lines = [line1]
        if line2_parts:
            lines.append(" | ".join(line2_parts))

        draw_text_block(plotted, lines, x1, max(30, y1 - 8), color=color, font_scale=0.55, thickness=2)

    return plotted


def run_image(model, source, save_dir, roi_current):
    img_path = Path(source)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"图片读取失败: {img_path}")

    pbar = tqdm(total=1, desc="image", ncols=100)

    plotted = predict_and_annotate(model, img, roi_current)

    pbar.update(1)
    pbar.close()

    out_path = Path(save_dir) / img_path.name
    cv2.imwrite(str(out_path), plotted)

    if VIEW_IMG:
        cv2.imshow("result", plotted)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_dir(model, source, save_dir, roi_current):
    image_files = list_images(source)
    if len(image_files) == 0:
        raise FileNotFoundError(f"目录下没有图片: {source}")

    pbar = tqdm(image_files, desc="dir", ncols=100)

    for img_path in pbar:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        plotted = predict_and_annotate(model, img, roi_current)

        out_path = Path(save_dir) / img_path.name
        cv2.imwrite(str(out_path), plotted)

        if VIEW_IMG:
            cv2.imshow("result", plotted)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    if VIEW_IMG:
        cv2.destroyAllWindows()


def run_video(model, source, save_dir, roi_current):
    video_path = Path(source)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"视频打开失败: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    out_path = Path(save_dir) / f"{video_path.stem}_onnx_pred.mp4"

    writer = None
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="video", ncols=100)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        plotted = predict_and_annotate(model, frame, roi_current)

        if writer is None:
            out_h, out_w = plotted.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

        writer.write(plotted)
        pbar.update(1)

        if VIEW_IMG:
            cv2.imshow("result", plotted)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    pbar.close()
    cap.release()

    if writer is not None:
        writer.release()

    if VIEW_IMG:
        cv2.destroyAllWindows()


def main():
    source = get_source()

    if not Path(WEIGHTS).exists():
        raise FileNotFoundError(f"ONNX 模型不存在: {WEIGHTS}")
    if not Path(source).exists():
        raise FileNotFoundError(f"输入路径不存在: {source}")

    roi_current = get_active_roi_current()

    save_dir = Path(SAVE_DIR) / RUN_MODE
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLOONNXDetector(
        weights=WEIGHTS,
        imgsz=IMGSZ,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        classes=CLASSES,
        use_gpu=USE_GPU,
    )

    if RUN_MODE == "image":
        run_image(model, source, save_dir, roi_current)
    elif RUN_MODE == "dir":
        run_dir(model, source, save_dir, roi_current)
    elif RUN_MODE == "video":
        run_video(model, source, save_dir, roi_current)
    else:
        raise ValueError("RUN_MODE 只能是 image / video / dir")

    print(f"\n结果已保存到: {save_dir}")


if __name__ == "__main__":
    main()
