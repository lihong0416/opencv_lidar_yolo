import traceback
import cv2
import numpy as np
import algl_gantry_position_package.configs.bay_info as bay_info

from algorithms_package.algl_utils.ImageProcess import ImageProcess

from algorithms_package.algl_utils.config_util import get_algl_config

from algorithms_package.configs.algl_config_base import AlglGantryPositionConfig

ALGL_CONFIG: AlglGantryPositionConfig = get_algl_config()

image_process = ImageProcess()


def calculate_bias(corner_point, bottom_mid_point, roi_region):
    x = corner_point[0] + roi_region[0] - bottom_mid_point[0]
    y = corner_point[1] + roi_region[1] - bottom_mid_point[1]
    return ALGL_CONFIG.BIAS_COEF_X * x + ALGL_CONFIG.BIAS_COEF_Y * y + ALGL_CONFIG.BIAS_CONSTANT


def get_yellow_corner_from_roi_yolo(bay_no, bay_size, img, roi_region, bay_detector, return_debug_info=False):
    """
    检测黄色角点

    Args:
        img: 输入图像
        roi_region: ROI区域 (x1, y1, x2, y2)
        bay_detector: 检测器
        return_debug_info: 是否返回debug信息（包括检测框坐标和置信度）

    Returns:
        如果 return_debug_info=False: 返回 corner_point 或空列表
        如果 return_debug_info=True: 返回 (corner_point, debug_info) 其中 debug_info 包含检测框和置信度
    """
    # 剪切图片roi区域的子图
    x1, y1, x2, y2 = roi_region
    # 确保坐标有效
    height, width = img.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)
    # 裁剪ROI
    roi = img[y1:y2, x1:x2]
    roi_img = roi
    # infer方法需要传入列表，返回格式为 list[list[tuple]]
    # tuple格式: (klass_id, klass_name, score, (x1, y1, x2, y2), (xo, yo, w, h))
    pred = bay_detector.infer([roi_img])
    # Process detections
    corner_points = []
    debug_info = {"roi_region": roi_region, "detections": []}  # [(x1, y1, x2, y2, score, class_name), ...]

    if len(pred[0]):
        for res in pred[0]:
            klass_id, klass_name, score, (x1_det, y1_det, x2_det, y2_det), (xo, yo, w, h) = res
            if float(score) < 0.9:
                continue
            x1_det, y1_det, x2_det, y2_det = int(x1_det), int(y1_det), int(x2_det), int(y2_det)
            x0_det = (x1_det + x2_det) / 2
            width = x2_det - x1_det
            height = y2_det - y1_det
            ratio = height / width
            if not (ratio > 3 and ratio < 10):
                continue

            one_eighth_height = (y2 - y1) / 8
            # print("quarter_height:  ",quarter_height,"  y1_det:  ",y1_det,"  y2_det:  ",y2)
            if y1_det < one_eighth_height or y2_det > 7 * one_eighth_height:
                continue
            # 存储检测框在原图上的坐标
            debug_info["detections"].append(
                {
                    "box_in_roi": (x1_det, y1_det, x2_det, y2_det),
                    "box_in_image": (
                        x1_det + roi_region[0],
                        y1_det + roi_region[1],
                        x2_det + roi_region[0],
                        y2_det + roi_region[1],
                    ),
                    "score": float(score),
                    "class_name": klass_name,
                }
            )
            corner_points.append((x0_det, y1_det))
    if len(corner_points) == 2 and (bay_no == "02" or bay_no == "32"):
        left_point = corner_points[0]
        right_point = corner_points[1]
        if left_point[0] > right_point[0]:
            tmp_point = right_point
            right_point = left_point
            left_point = tmp_point
        if bay_size == "40":
            corner_points = [left_point]
        else:
            corner_points = [right_point]
    result_point = corner_points[0] if len(corner_points) > 0 else corner_points

    if return_debug_info:
        return result_point, debug_info
    return result_point


def get_bias_from_image(bay_no, bay_size, img, bottom_mid_point, roi_region, bay_detector, return_debug_info=False):
    """
    从图像计算偏差

    Args:
        return_debug_info: 是否返回debug信息

    Returns:
        如果 return_debug_info=False: 返回 bias 或 None
        如果 return_debug_info=True: 返回 (bias, debug_info) 其中 bias 可能为 None
    """
    if return_debug_info:
        corner_point, debug_info = get_yellow_corner_from_roi_yolo(
            bay_no, bay_size, img, roi_region, bay_detector, return_debug_info=True
        )
        debug_info["bottom_mid_point"] = bottom_mid_point

        if corner_point is None or len(corner_point) == 0:
            debug_info["corner_point"] = None
            return None, debug_info

        debug_info["corner_point"] = corner_point
        bias = calculate_bias(corner_point, bottom_mid_point, roi_region)
        debug_info["bias"] = bias
        return bias, debug_info
    else:
        corner_point = get_yellow_corner_from_roi_yolo(bay_no, bay_size, img, roi_region, bay_detector)
        if corner_point is None or len(corner_point) == 0:
            print("corner_point is none or empty")
            return None
        return calculate_bias(corner_point, bottom_mid_point, roi_region)


def get_map_gantry_pos(stack_no, bay_no, bay_size):
    try:
        map_gantry_pos = bay_info.bay_map[stack_no][bay_no][bay_size]["pos"]
        return map_gantry_pos
    except Exception as e:
        return None


def get_vision_gantry_bias(camera_id, img, stack_no, bay_no, bay_size, bay_detector, return_debug_info=False):
    """
    获取视觉定位偏差

    Args:
        camera_id: 相机ID
        img: 原始图像
        stack_no: 堆场号
        bay_no: 贝位号
        bay_size: 贝位尺寸
        bay_detector: 检测器
        return_debug_info: 是否返回debug信息（包含矫正后的图像和检测信息）

    Returns:
        如果 return_debug_info=False: 返回 bias(米) 或 None
        如果 return_debug_info=True: 返回 (bias, debug_info) 其中 debug_info 包含:
            - rectified_image: 矫正后的图像
            - roi_region: ROI区域
            - detections: 检测结果列表
            - corner_point: 检测到的角点
            - bias_cm: 偏差(厘米)
            - bias_m: 偏差(米)
    """
    try:
        rectified_img = image_process.rectify_frame(img, str(camera_id))

        roi_region = ALGL_CONFIG.CAMERA_CROP_ROI[str(camera_id)]["ROI_REGION"]
        bottom_mid_point = ALGL_CONFIG.CAMERA_CROP_ROI[str(camera_id)]["BOTTOM_MID_POINT"]

        if return_debug_info:
            bias, debug_info = get_bias_from_image(
                bay_no, bay_size, rectified_img, bottom_mid_point, roi_region, bay_detector, return_debug_info=True
            )
            debug_info["rectified_image"] = rectified_img
            debug_info["stack_no"] = stack_no
            debug_info["bay_no"] = bay_no
            debug_info["bay_size"] = bay_size
            debug_info["bias_cm"] = bias
            debug_info["bias_m"] = bias / 100 if bias is not None else None
            return debug_info["bias_m"], debug_info
        else:
            bias = get_bias_from_image(bay_no, bay_size, rectified_img, bottom_mid_point, roi_region, bay_detector)
            return bias / 100 if bias is not None else None

    except Exception as e:
        print(f"Error in get_vision_gantry_bias: {e}")
        print(traceback.format_exc())
        if return_debug_info:
            return None, {"error": str(e)}
        return None
