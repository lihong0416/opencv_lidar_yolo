import ast
import cv2
import torch
import numpy as np
import onnxruntime as ort
from pathlib import Path
from tqdm import tqdm


# "image" / "video" / "dir"
RUN_MODE = "video"

# 模型路径
WEIGHTS = r"D:\zhenjue_pro\dachefangzhuang\model\best_0509_mubiaojianc.onnx"

# 输入路径
IMAGE_SOURCE = r"D:\zhenjue_pro\dachefangzhuang\img.png"
VIDEO_SOURCE = r"D:\zhenjue\20260508\655-大车防撞夜间测例\C21\C21_20260422_203700_20260422_203725.mp4"
DIR_SOURCE   = r"D:\zhenjue\651_dachefangzhuang_gongchengche\C18"

# 输出目录
SAVE_DIR = r"D:/zhenjue_pro/dachefangzhuang/output/"

# 推理参数
IMGSZ = 640
CONF_THRES = 0.55
IOU_THRES = 0.50
DEVICE = "0" if torch.cuda.is_available() else "cpu"

# 显示
VIEW_IMG = False

# 只检测某些类别可写成 [0,1,2]，否则 None
CLASSES = None

# 线宽
LINE_THICKNESS = 3

# 默认类别名
DEFAULT_CLASS_NAMES = {
    0: "car",
    1: "container",
    2: "fence",
    3: "garbage",
    4: "ladder",
    5: "person",
    6: "rtg",
    7: "traffic_cones",
    8: "truck",
    9: "bigtruk",
}

# 是否启用裁剪
ENABLE_CROP = True

# 裁剪区域
# C18: 700, 0, 2410, 1440
#bucaijian :700, 0, 2560, 1440
# C19: 150, 0, 1900, 1440
#bucaijian:0, 0, 1900, 1440
# C20: 250, 0, 1950, 1440
#bucaijian:0, 0, 1950, 1440
# C21: 680, 0, 2320, 1440
#bucaijian:680, 0, 2560, 1440
CROP_X1 = 680
CROP_Y1 = 0
CROP_X2 = 2560
CROP_Y2 = 1440


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".mpeg", ".mpg", ".m4v", ".dav"}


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
    裁剪
    """
    h, w = img.shape[:2]

    x1 = max(0, min(CROP_X1, w))
    y1 = max(0, min(CROP_Y1, h))
    x2 = max(0, min(CROP_X2, w))
    y2 = max(0, min(CROP_Y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"裁剪区域无效: ({x1}, {y1}) -> ({x2}, {y2}), 当前图像尺寸: {w}x{h}")

    return img[y1:y2, x1:x2]


def maybe_crop_frame(img):
    """
    根据开关决定是否裁剪
    """
    if ENABLE_CROP:
        return crop_frame(img)
    return img


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """
    与 YOLO 常用前处理一致：等比例缩放 + padding
    返回:
        img_out: 处理后的图
        ratio: 缩放比例
        (dw, dh): 左右/上下各自的 padding
    """
    shape = img.shape[:2]  # (h, w)

    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def xywh2xyxy(x):
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # x1
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # y1
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # x2
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # y2
    return y


def clip_boxes(boxes, shape):
    h, w = shape[:2]
    boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, w - 1)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, h - 1)
    return boxes


def scale_boxes_to_original(boxes, ratio, dwdh, original_shape):
    """
    将 letterbox 后的坐标映射回原图
    """
    dw, dh = dwdh
    boxes[:, [0, 2]] -= dw
    boxes[:, [1, 3]] -= dh
    boxes[:, :4] /= ratio
    boxes = clip_boxes(boxes, original_shape)
    return boxes


def box_iou(box, boxes):
    """
    box: (4,)
    boxes: (N,4)
    """
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    union = area1 + area2 - inter + 1e-7
    return inter / union


def nms_numpy(boxes, scores, iou_thres):
    """
    单类 NMS
    """
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        ious = box_iou(boxes[i], boxes[order[1:]])
        inds = np.where(ious <= iou_thres)[0]
        order = order[inds + 1]

    return keep


def multiclass_nms(boxes, scores, class_ids, iou_thres):
    """
    按类别分别做 NMS
    """
    keep_all = []
    unique_classes = np.unique(class_ids)

    for c in unique_classes:
        inds = np.where(class_ids == c)[0]
        keep = nms_numpy(boxes[inds], scores[inds], iou_thres)
        keep_all.extend(inds[keep].tolist())

    keep_all = sorted(keep_all, key=lambda i: scores[i], reverse=True)
    return keep_all


def load_class_names(session):
    """
    优先读取 onnx metadata 里的 names
    读不到就用 DEFAULT_CLASS_NAMES
    """
    class_names = None
    try:
        meta = session.get_modelmeta().custom_metadata_map
        if meta and "names" in meta:
            parsed = ast.literal_eval(meta["names"])
            if isinstance(parsed, dict):
                class_names = {int(k): str(v) for k, v in parsed.items()}
            elif isinstance(parsed, list):
                class_names = {i: str(v) for i, v in enumerate(parsed)}
    except Exception:
        class_names = None

    if class_names is None:
        class_names = DEFAULT_CLASS_NAMES.copy()

    return class_names


def load_onnx_model(weight_path):
    available_providers = ort.get_available_providers()

    if DEVICE != "cpu" and "CUDAExecutionProvider" in available_providers:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(str(weight_path), providers=providers)
    input_name = session.get_inputs()[0].name
    output_names = [out.name for out in session.get_outputs()]
    class_names = load_class_names(session)

    return session, input_name, output_names, class_names


def preprocess(img):
    """
    BGR -> RGB
    HWC -> CHW
    uint8 -> float32 / 255
    """
    img_lb, ratio, dwdh = letterbox(img, new_shape=(IMGSZ, IMGSZ))
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1))
    img_chw = np.ascontiguousarray(img_chw, dtype=np.float32) / 255.0
    img_input = np.expand_dims(img_chw, axis=0)
    return img_input, ratio, dwdh


def postprocess(pred, original_img_shape, ratio, dwdh, class_names):
    if isinstance(pred, list):
        pred = pred[0]

    pred = np.array(pred)

    if pred.ndim == 3:
        pred = pred[0]

    if pred.ndim != 2:
        raise ValueError(f"不支持的输出 shape: {pred.shape}")

    if pred.shape[0] < pred.shape[1]:
        pred = pred.T

    if pred.shape[1] < 5:
        raise ValueError(f"输出通道数异常，shape={pred.shape}")

    boxes = pred[:, :4]
    cls_scores = pred[:, 4:]

    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

    keep = scores >= CONF_THRES

    if CLASSES is not None:
        keep &= np.isin(class_ids, np.array(CLASSES))

    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32), np.array([]), np.array([], dtype=np.int32)

    boxes = xywh2xyxy(boxes)
    boxes = scale_boxes_to_original(boxes, ratio, dwdh, original_img_shape)

    keep = multiclass_nms(boxes, scores, class_ids, IOU_THRES)

    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    return boxes, scores, class_ids


def plot_detections(img, boxes, scores, class_ids, class_names):
    plotted = img.copy()

    for box, score, cls_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box.astype(int).tolist()
        cls_name = class_names.get(int(cls_id), str(int(cls_id)))
        label = f"{cls_name} {score:.2f}"

        cv2.rectangle(plotted, (x1, y1), (x2, y2), (0, 255, 0), LINE_THICKNESS)

        font_scale = 0.6
        font_thickness = 2
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        text_y1 = max(0, y1 - th - 6)
        text_y2 = y1
        text_x2 = x1 + tw + 4

        cv2.rectangle(plotted, (x1, text_y1), (text_x2, text_y2), (0, 255, 0), -1)
        cv2.putText(
            plotted,
            label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            font_thickness,
            cv2.LINE_AA
        )

    return plotted


def predict_and_plot(session, input_name, output_names, img, class_names):
    img_input, ratio, dwdh = preprocess(img)
    outputs = session.run(output_names, {input_name: img_input})

    boxes, scores, class_ids = postprocess(
        outputs[0],
        original_img_shape=img.shape,
        ratio=ratio,
        dwdh=dwdh,
        class_names=class_names
    )

    plotted = plot_detections(img, boxes, scores, class_ids, class_names)
    return plotted


def run_image(session, input_name, output_names, class_names, source, save_dir):
    img_path = Path(source)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"图片读取失败: {img_path}")

    pbar = tqdm(total=1, desc="image", ncols=100)

    img_for_infer = maybe_crop_frame(img)
    plotted = predict_and_plot(session, input_name, output_names, img_for_infer, class_names)

    pbar.update(1)
    pbar.close()

    out_path = Path(save_dir) / img_path.name
    cv2.imwrite(str(out_path), plotted)

    if VIEW_IMG:
        cv2.imshow("result", plotted)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_dir(session, input_name, output_names, class_names, source, save_dir):
    image_files = list_images(source)
    if len(image_files) == 0:
        raise FileNotFoundError(f"目录下没有图片: {source}")

    pbar = tqdm(image_files, desc="dir", ncols=100)

    for img_path in pbar:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        img_for_infer = maybe_crop_frame(img)
        plotted = predict_and_plot(session, input_name, output_names, img_for_infer, class_names)

        out_path = Path(save_dir) / img_path.name
        cv2.imwrite(str(out_path), plotted)

        if VIEW_IMG:
            cv2.imshow("result", plotted)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    if VIEW_IMG:
        cv2.destroyAllWindows()


def run_video(session, input_name, output_names, class_names, source, save_dir):
    video_path = Path(source)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"视频打开失败: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    out_path = Path(save_dir) / f"{video_path.stem}_pred.mp4"

    writer = None
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="video", ncols=100)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_for_infer = maybe_crop_frame(frame)
        plotted = predict_and_plot(session, input_name, output_names, frame_for_infer, class_names)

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
        raise FileNotFoundError(f"模型不存在: {WEIGHTS}")
    if not Path(source).exists():
        raise FileNotFoundError(f"输入路径不存在: {source}")

    save_dir = Path(SAVE_DIR) / RUN_MODE
    save_dir.mkdir(parents=True, exist_ok=True)

    session, input_name, output_names, class_names = load_onnx_model(WEIGHTS)

    if RUN_MODE == "image":
        run_image(session, input_name, output_names, class_names, source, save_dir)
    elif RUN_MODE == "dir":
        run_dir(session, input_name, output_names, class_names, source, save_dir)
    elif RUN_MODE == "video":
        run_video(session, input_name, output_names, class_names, source, save_dir)

    print(f"\n结果已保存到: {save_dir}")


if __name__ == "__main__":
    main()