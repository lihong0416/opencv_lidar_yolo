from collections import deque
from dataclasses import dataclass
import time
import numpy as np
from rtg_common_package.action_util import OnnxDetectionResult
from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig
from algorithms_package.algl_utils.ImageProcess import ImageProcess
from algl_gantry_collision_detect_package.utils.segment_util_v2 import check_intersection_and_get_max_x_point, \
    check_intersection_and_get_min_x_point
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from rtg_common_package.action_util import ActionUtil
from loguru._logger import Logger as _Logger
import threading
import cv2


@dataclass
class CameraResult:
    frame_id: str
    stamp_ns: int
    model: ModelEnum | None
    obj_in_area: bool
    has_person: bool
    confidence: float
    distance: float
    object_type: str
    intersection_area: int
    intersection_points: list[np.ndarray]
    intersection_ratio: float


class CameraService:
    """
    相机服务类，处理相机防撞和分割模型检测结果，主要包括
    1. 处理相机检测结果，判断物体是否在检测区域内
    2. 计算物体距离
    3. 缓存检测结果，提供平滑结果
    4. 提供综合检测结果接口
    """

    def __init__(self, config: AlglGantryCollisionDetectConfig, logger: _Logger, window_size: int = 5):
        self.algl_config = config
        self.logger = logger
        self.image_process = ImageProcess()

        # 分割模型，相交面积阈值
        self.area_threshold_config = {
            "truck": 0.02,  # 集卡相交面积比例
            "van": 0.02,  # 工程车相交面积比例
        }

        # 检测模型可靠阈值（置信度），低于该阈值的需要进行连续检测
        self.reliable_conf_threshold = 0.6
        self.low_conf_streak_threshold = 3  # 低置信度连续出现次数阈值

        # 检测结果缓存窗口大小, 用于平滑结果, 默认5帧
        self.window_size = window_size
        self.camera_result_map: dict[int, dict[ModelEnum, deque[CameraResult]]] = {}
        self.low_conf_streak: dict[int, dict[ModelEnum, int]] = {}
        self.camera_result_map_lock = threading.Lock()

        self.intersection_ratio_threshold = 0.1  # 交叉比阈值：普通类别中心点不在ROI时，交集比例超过该值也认为进入ROI
        self.c20_c21_rtg_truck_intersection_ratio_threshold = 0.3  # C20/C21下rtg/truck额外交集比例阈值
        self.c20_c21_side_in_roi_ratio_max = 0.9  # C20/C21下rtg/truck指定边长进入ROI的比例不能超过90%
        self.c20_c21_rtg_truck_classes = {"rtg", "truck"}  # 只对这两个类别启用额外判断
        self.c20_c21_special_device_ids = {31, 32}

        # 检测ROI mask缓存：避免每个bbox都循环调用 is_point_in_mask，现场实时更稳
        # key: device_id, value: (roi_mask, detect_area_fingerprint)
        self.detect_roi_mask_cache: dict[int, tuple[np.ndarray, tuple[int, ...]]] = {}

    def clear_cache(self, model: ModelEnum | None = None):
        """清除检测结果缓存"""
        if model is None:
            self.camera_result_map.clear()
            self.low_conf_streak.clear()
        else:
            for device_id in self.camera_result_map:
                if model in self.camera_result_map[device_id]:
                    self.camera_result_map[device_id][model].clear()
            for device_id in self.low_conf_streak:
                if model in self.low_conf_streak[device_id]:
                    self.low_conf_streak[device_id][model] = 0

    def get_detect_area(self, model: ModelEnum, device_id: int) -> np.ndarray:
        detect_area = []
        if model == ModelEnum.GANTRY_COLLISION_SEG:
            detect_area = self.algl_config.DETECT_TRUCK_AREA.get(str(device_id), [])
        elif model == ModelEnum.GANTRY_COLLISION:
            detect_area = self.algl_config.DETECT_AREA.get(str(device_id), [])
        return np.array(detect_area).reshape(-1, 2)

    def get_det_crop_dict(self, device_id: int):
        dec_crop_dict = self.algl_config.DET_CROP_DICT.get(device_id, [])

        return dec_crop_dict

    def get_seg_crop_dict(self, device_id: int):
        seg_crop_dict = self.algl_config.SEG_CROP_DICT.get(device_id, [])

        return seg_crop_dict

    def camera_process(self, result: OnnxDetectionResult) -> CameraResult:
        """
        相机检测结果处理
        :param self: self
        :param result: 模型检测结果
        :type result: OnnxDetectionResult
        :return: 相机检测结果
        :rtype: CameraResult
        """
        frame_id = ActionUtil.extract_frame_id(result.frame_id)
        device_id = result.device_id
        obj_in_area: bool = False
        has_person: bool = False
        confidence: float = 0.0
        min_x: float = -1
        min_y: float = -1
        max_x: float = -1
        max_y: float = -1
        distance: float = 9999.0
        object_type: str = ""
        detect_area: np.ndarray = self.get_detect_area(ModelEnum.GANTRY_COLLISION, device_id)

        best_intersection_area: int = 0
        intersection_area: int = 0
        intersection_ratio: float = 0.0
        best_intersection_ratio: float = 0.0

        for class_id, class_name, score, (x1, y1, x2, y2) in zip(result.class_ids, result.class_names, result.scores,
                                                                 result.bboxes):
            # FIXME 排除truck类别的检测结果，避免与分割模型结果冲突
            if class_name == 'bigtruck' or class_name == 'garbage' or class_name == 'car':
                continue

            xo, yo = (x1 + x2) / 2, (y1 + y2) / 2
            obj_in_area = self.image_process.is_point_in_mask(
                (int(xo), int(yo)), detect_area
            )

            bbox = np.array([x1, y1, x2, y2])
            intersection_ratio, intersection_area, _ = self.compute_bbox_intersection_ratio(bbox, detect_area)

            if not obj_in_area:
                if self._need_c20_c21_rtg_truck_extra_check(device_id, class_name):
                    # C20/C21下rtg/truck中心点不在ROI时，不能再只按0.1交集比例放行：
                    # C20检查bbox左边边长进入ROI的比例，C21检查bbox右边边长进入ROI的比例；
                    # 同时交集面积比例必须大于0.3，且指定边长进入ROI的比例不能超过90%。
                    side_in_roi_ratio_ok = self._is_required_side_in_roi_ratio_ok(
                        device_id=device_id,
                        bbox=bbox,
                        detect_area=detect_area
                    )
                    obj_in_area = (
                            intersection_ratio > self.c20_c21_rtg_truck_intersection_ratio_threshold
                            and side_in_roi_ratio_ok
                    )
                else:
                    # 其他类别、其他相机保持原逻辑：只要目标框进入待测区域的比例超过0.1，就判定为进入区域。
                    if intersection_ratio > self.intersection_ratio_threshold:
                        obj_in_area = True

            if obj_in_area:
                # 由于安装视角，C18、C21视野是从右到左的， C19、C20视野是从左到右的
                # 因此在判断距离时，C18、C21以bbox右边界为准，取最靠近右侧的值；C19、C20以bbox左边界为准，取最靠近左侧的值
                if device_id in [29, 32]:
                    if x2 > max_x:
                        max_x = x2
                        distance = self._get_distance(max_x, device_id, ModelEnum.GANTRY_COLLISION)
                        confidence = score
                        match class_name:
                            case 'person':
                                has_person = True
                                object_type = class_name
                                best_intersection_ratio = intersection_ratio
                                best_intersection_area = intersection_area
                            case 'rtg' | 'truck' | 'fence':
                                object_type = class_name
                            case _:
                                object_type = 'other'
                else:
                    if x1 < min_x or min_x == -1:
                        min_x = x1
                        distance = self._get_distance(min_x, device_id, ModelEnum.GANTRY_COLLISION)
                        confidence = score
                        best_intersection_ratio = intersection_ratio
                        best_intersection_area = intersection_area
                        match class_name:
                            case 'person':
                                has_person = True
                                object_type = class_name
                            case 'rtg' | 'truck' | 'fence':
                                object_type = class_name
                            case _:
                                object_type = 'other'

                self.logger.debug(
                    f"camera detect processed result - Device: {device_id}, Frame: {frame_id}, ObjInArea: {obj_in_area}, HasPerson: {has_person}, Confidence: {confidence:.3f}, Distance: {distance:.2f}, ObjectType: {object_type}")

        # 低置信度且未连续出现的结果不认为有效，避免偶尔的误检导致误报警
        low_conf_streak = self._update_low_conf_streak(
            device_id,
            ModelEnum.GANTRY_COLLISION,
            obj_in_area,
            confidence
        )

        if obj_in_area and confidence < self.reliable_conf_threshold and low_conf_streak < self.low_conf_streak_threshold:
            obj_in_area = False
            has_person = False
            confidence = 0.0
            distance = 9999.0
            object_type = ""

        camera_result = CameraResult(
            frame_id=frame_id,
            stamp_ns=result.stamp_ns,
            model=ModelEnum.GANTRY_COLLISION,
            obj_in_area=obj_in_area,
            has_person=has_person,
            confidence=confidence,
            distance=distance,
            object_type=object_type,
            intersection_area=best_intersection_area,
            intersection_points=[],
            intersection_ratio=best_intersection_ratio
        )

        with self.camera_result_map_lock:
            self._push_camera_result(device_id, ModelEnum.GANTRY_COLLISION, camera_result)

        return camera_result

    def camera_segment_process(self, result: OnnxDetectionResult) -> CameraResult:
        frame_id = ActionUtil.extract_frame_id(result.frame_id)
        device_id = result.device_id
        has_person: bool = False
        confidence: float = 0.0
        distance: float = 9999.0
        object_type: str = ""
        region_polygon: np.ndarray = self.get_detect_area(ModelEnum.GANTRY_COLLISION_SEG, device_id)

        truck_in_lane: bool = False
        global_x_point = None
        global_x = -1.0
        max_intersection_area = 0
        max_total_seg_area = 0
        intersection_points: list[np.ndarray] = []
        intersection_ratio: float = 0.0

        total_seg_area: int = 0
        intersection_area: int = 0
        contour_points_list: list[np.ndarray] = []
        for class_name, score, (x1, y1, x2, y2), mask in zip(result.class_names, result.scores, result.bboxes,
                                                             result.masks):
            if class_name not in self.area_threshold_config.keys():
                continue

            # 由于安装视角，C18、C21视野是从右到左的， C19、C20视野是从左到右的
            # 因此在判断距离时，C18、C21以bbox右边界为准，取最靠近右侧的值；C19、C20以bbox左边界为准，取最靠近左侧的值
            if device_id in [29, 32]:
                is_in, max_x_point, max_x, total_seg_area, intersection_area, contour_points_list = check_intersection_and_get_max_x_point(
                    mask, region_polygon)

                intersection_ratio = intersection_area / total_seg_area if total_seg_area > 0 else 0.0
                if is_in and max_x is not None and intersection_ratio > self.area_threshold_config.get(class_name, 0):
                    truck_in_lane = True
                    confidence = score
                    object_type = class_name
                    if max_x > global_x:
                        global_x = max_x
                        global_x_point = max_x_point
                        max_intersection_area = intersection_area
                        max_total_seg_area = total_seg_area
                        intersection_points = contour_points_list
            else:
                is_in, min_x_point, min_x, total_seg_area, intersection_area, contour_points_list = check_intersection_and_get_min_x_point(
                    mask, region_polygon)

                intersection_ratio = intersection_area / total_seg_area if total_seg_area > 0 else 0.0
                if is_in and min_x is not None and intersection_ratio > self.area_threshold_config.get(class_name, 0):
                    truck_in_lane = True
                    confidence = score
                    object_type = class_name
                    if min_x < global_x or global_x == -1:
                        global_x = min_x
                        global_x_point = min_x_point
                        max_intersection_area = intersection_area
                        max_total_seg_area = total_seg_area
                        intersection_points = contour_points_list

        if truck_in_lane:
            distance = self._get_distance(global_x, device_id, ModelEnum.GANTRY_COLLISION_SEG)
            self.logger.debug(
                f"camera truck processed result - Device: {device_id}, Frame: {frame_id}, ObjInArea: {truck_in_lane}, HasPerson: {has_person}, Confidence: {confidence:.3f}, Distance: {distance:.2f}, ObjectType: {object_type}, pointX: {global_x}")
        elif intersection_area > 0 and contour_points_list is not None:
            # 即使不在区域内，但如果有相交面积，也记录一下最大的相交面积和对应的轮廓点，供后续分析使用
            max_intersection_area = intersection_area
            intersection_points = contour_points_list

        camera_result = CameraResult(
            frame_id=frame_id,
            model=ModelEnum.GANTRY_COLLISION_SEG,
            stamp_ns=result.stamp_ns,
            obj_in_area=truck_in_lane,
            has_person=has_person,
            confidence=confidence,
            distance=distance,
            object_type=object_type,
            intersection_area=max_intersection_area,
            intersection_points=intersection_points,
            intersection_ratio=intersection_ratio
        )

        with self.camera_result_map_lock:
            self._push_camera_result(device_id, ModelEnum.GANTRY_COLLISION_SEG, camera_result)

        return camera_result

    def get_compact_camera_result(self, device_id: int) -> CameraResult:
        """获取相机检测结果的综合表示形式，对检测和分割最近的检测结果进行比较"""
        detect_result: CameraResult = None
        seg_result: CameraResult = None
        with self.camera_result_map_lock:
            detect_result = self._get_compact_camera_result(device_id, ModelEnum.GANTRY_COLLISION)
            seg_result = self._get_compact_camera_result(device_id, ModelEnum.GANTRY_COLLISION_SEG)

        # 根据检测结果选择最近的结果
        if detect_result is not None and seg_result is not None:
            if detect_result.obj_in_area and seg_result.obj_in_area:
                # 如果检测和分割模型都检测到物体，则使用距离较近的结果
                if detect_result.distance <= seg_result.distance:
                    return detect_result
                else:
                    return seg_result
            elif detect_result.obj_in_area:
                return detect_result
            elif seg_result.obj_in_area:
                return seg_result
            else:
                # 如果都没有检测到行人，也根据时间戳选择最新的结果，优先使用在区域内的结果
                if detect_result.stamp_ns >= seg_result.stamp_ns:
                    return detect_result
                else:
                    return seg_result

        return seg_result or detect_result or CameraResult(
            frame_id="",
            stamp_ns=0,
            model=None,
            obj_in_area=False,
            has_person=False,
            confidence=0.0,
            distance=9999.0,
            object_type="",
            intersection_area=0,
            intersection_points=[],
            intersection_ratio=0.0
        )

    def _get_compact_camera_result(self, device_id: int, model: ModelEnum | None) -> CameraResult | None:
        """获取相机对应模型检测结果的综合表示形式，在检测区域内的最新结果，不在区域内则返回None"""
        if self.camera_result_map.get(device_id) is None:
            return None

        if model is None:
            return None

        if self.camera_result_map[device_id].get(model) is None:
            return None

        # 综合窗口内的结果，取最后一个在区域内的结果作为最终结果
        camera_results = self.camera_result_map[device_id][model]
        final_result = next((result for result in reversed(camera_results) if result.obj_in_area), None)
        if final_result is None and len(camera_results) > 0:
            return camera_results[-1]  # 如果窗口内没有在区域内的结果，则返回最新的结果（可能不在区域内）
        return final_result

    def _get_distance(self, x, device_id, model: ModelEnum) -> float:
        if model == ModelEnum.GANTRY_COLLISION:
            k = self.algl_config.DIS_K[str(device_id)]
            crop_area = self.get_det_crop_dict(device_id)
            if len(crop_area) > 0:
                x += crop_area[0]
        else:
            k = self.algl_config.DIS_TRUCK_K[str(device_id)]
            crop_area = self.get_seg_crop_dict(device_id)
            if len(crop_area) > 0:
                x += crop_area[0]

        self.logger.info(
            f"【{model}】float({k[0]})*{x}**4 + float({k[1]})*{x}**3 + float({k[2]})*{x}**2 + float({k[3]})*{x} + float({k[4]})")
        return float(k[0]) * x ** 4 + float(k[1]) * x ** 3 + float(k[2]) * x ** 2 + float(k[3]) * x + float(k[4])

    def _push_camera_result(self, device_id: int, model: ModelEnum, camera_result: CameraResult):
        if self.camera_result_map.get(device_id) is None:
            self.camera_result_map[device_id] = {}

        if self.camera_result_map[device_id].get(model) is None:
            self.camera_result_map[device_id][model] = deque(maxlen=self.window_size)

        self.camera_result_map[device_id][model].append(camera_result)

    def _update_low_conf_streak(self, device_id: int, model: ModelEnum, obj_in_area: bool, confidence: float) -> int:
        if self.low_conf_streak.get(device_id) is None:
            self.low_conf_streak[device_id] = {}

        if self.low_conf_streak[device_id].get(model) is None:
            self.low_conf_streak[device_id][model] = 0

        if obj_in_area and confidence < self.reliable_conf_threshold:
            self.low_conf_streak[device_id][model] += 1
        else:
            self.low_conf_streak[device_id][model] = 0

        return self.low_conf_streak[device_id][model]

    def _need_c20_c21_rtg_truck_extra_check(self, device_id: int, class_name: str) -> bool:

        return (
                device_id in self.c20_c21_special_device_ids
                and class_name in self.c20_c21_rtg_truck_classes
        )

    def _is_required_side_in_roi_ratio_ok(self, device_id: int, bbox: np.ndarray, detect_area: np.ndarray) -> bool:
        """
        C20/C21下rtg/truck的侧边过滤逻辑：
            C20：统计bbox左边边长进入ROI的比例
            C21：统计bbox右边边长进入ROI的比例

        返回 True 的条件：
            1. 指定边长确实有进入ROI，即比例 > 0
            2. 指定边长进入ROI的比例不能超过90%
        """
        side_in_roi_ratio = self._compute_required_side_in_roi_ratio(
            device_id=device_id,
            bbox=bbox,
            detect_area=detect_area
        )

        return 0.0 < side_in_roi_ratio <= self.c20_c21_side_in_roi_ratio_max

    def _get_or_create_detect_roi_mask(self, device_id: int, detect_area: np.ndarray,
                                       bbox: np.ndarray) -> np.ndarray | None:
        """
        获取检测ROI的二值mask。

        这里采用“懒加载 + 缓存”的方式：
            1. 第一次遇到某个device_id时，把ROI polygon栅格化成mask；
            2. 后续同一相机直接复用mask；
            3. 如果bbox超出当前mask尺寸，则自动扩容并重新绘制ROI。

        这样后面判断边长进入ROI比例时，只需要做NumPy切片，不再逐点循环。
        """
        if detect_area is None or len(detect_area) < 3:
            return None

        poly = np.array(detect_area, dtype=np.int32).reshape(-1, 2)
        if poly.size == 0:
            return None

        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        required_w = max(int(np.max(poly[:, 0])), x1, x2, 0) + 2
        required_h = max(int(np.max(poly[:, 1])), y1, y2, 0) + 2
        if required_w <= 1 or required_h <= 1:
            return None

        fingerprint = tuple(poly.flatten().tolist())
        cache_item = self.detect_roi_mask_cache.get(device_id)
        if cache_item is not None:
            cached_mask, cached_fingerprint = cache_item
            if (
                    cached_fingerprint == fingerprint
                    and cached_mask.shape[1] >= required_w
                    and cached_mask.shape[0] >= required_h
            ):
                return cached_mask

        # 如果已有mask但尺寸不够，则只扩容不缩小，避免频繁重新申请内存
        if cache_item is not None and cache_item[1] == fingerprint:
            old_mask = cache_item[0]
            required_h = max(required_h, old_mask.shape[0])
            required_w = max(required_w, old_mask.shape[1])

        roi_mask = np.zeros((required_h, required_w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [poly], 1)
        self.detect_roi_mask_cache[device_id] = (roi_mask, fingerprint)
        return roi_mask

    def _compute_required_side_in_roi_ratio(self, device_id: int, bbox: np.ndarray, detect_area: np.ndarray) -> float:
        """
        计算指定边长进入ROI的比例：
            C20/device_id=31：bbox左边边长
            C21/device_id=32：bbox右边边长

        优化点：
            不再for循环逐点调用is_point_in_mask；
            改为预先缓存ROI mask，然后对指定边长做NumPy切片统计。
        """
        if detect_area is None or len(detect_area) < 3:
            return 0.0

        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        if x2 <= x1 or y2 <= y1:
            return 0.0

        if device_id == 31:  # C20：左边边长
            check_x = x1
        elif device_id == 32:  # C21：右边边长
            check_x = x2
        else:
            return 0.0

        total_points = y2 - y1 + 1
        if total_points <= 0:
            return 0.0

        roi_mask = self._get_or_create_detect_roi_mask(
            device_id=device_id,
            detect_area=detect_area,
            bbox=bbox
        )
        if roi_mask is None:
            return 0.0

        # x不在mask范围内，说明这条边不可能进入ROI
        if check_x < 0 or check_x >= roi_mask.shape[1]:
            return 0.0

        # y方向裁剪到mask有效范围；超出图像/mask部分按“不在ROI”处理，分母仍使用原始边长
        y_start = max(y1, 0)
        y_end = min(y2, roi_mask.shape[0] - 1)
        if y_end < y_start:
            return 0.0

        side_values = roi_mask[y_start:y_end + 1, check_x]
        in_roi_count = int(np.count_nonzero(side_values))

        return in_roi_count / total_points

    def compute_bbox_intersection_ratio(self, bbox: np.ndarray, polygon_points: np.ndarray):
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
        ratio = intersection_area / bbox_area

        return ratio, intersection_area, bbox_area