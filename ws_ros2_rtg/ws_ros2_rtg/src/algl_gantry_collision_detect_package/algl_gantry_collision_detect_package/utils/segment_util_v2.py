import numpy as np
import time
import cv2

def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """
    使用射线法判断点是否在多边形内

    参数:
        points: 点数组，形状为[n, 2]
        polygon: 多边形点数组，形状为[m, 2]

    返回:
        np.ndarray: bool数组，长度为n
    """
    if points.size == 0 or polygon.shape[0] < 3:
        return np.zeros((points.shape[0],), dtype=bool)

    x = points[:, 0][:, None]
    y = points[:, 1][:, None]

    x1 = polygon[:, 0][None, :]
    y1 = polygon[:, 1][None, :]
    x2 = np.roll(x1, -1, axis=1)
    y2 = np.roll(y1, -1, axis=1)

    denom = y2 - y1
    cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (denom + 1e-12) + x1)
    inside = (np.count_nonzero(cond, axis=1) % 2) == 1
    return inside

def _intersection_mask_by_raster(seg_polygon: np.ndarray, target_polygon: np.ndarray):
    """
    使用栅格化方式计算相交区域掩码与面积

    返回:
        tuple: (相交掩码, 面积, 偏移原点[x0, y0])
    """
    if seg_polygon.shape[0] < 3 or target_polygon.shape[0] < 3:
        return None, 0, None

    seg_min = seg_polygon.min(axis=0)
    seg_max = seg_polygon.max(axis=0)
    tar_min = target_polygon.min(axis=0)
    tar_max = target_polygon.max(axis=0)

    min_xy = np.maximum(seg_min, tar_min)
    max_xy = np.minimum(seg_max, tar_max)

    if min_xy[0] > max_xy[0] or min_xy[1] > max_xy[1]:
        return None, 0, None

    x0 = int(np.floor(min_xy[0]))
    y0 = int(np.floor(min_xy[1]))
    x1 = int(np.ceil(max_xy[0]))
    y1 = int(np.ceil(max_xy[1]))

    w = x1 - x0 + 1
    h = y1 - y0 + 1
    if w <= 0 or h <= 0:
        return None, 0, None

    seg_shift = np.round(seg_polygon - np.array([x0, y0], dtype=np.int32)).astype(np.int32)
    tar_shift = np.round(target_polygon - np.array([x0, y0], dtype=np.int32)).astype(np.int32)

    seg_mask = np.zeros((h, w), dtype=np.uint8)
    tar_mask = np.zeros((h, w), dtype=np.uint8)

    cv2.fillPoly(seg_mask, [seg_shift], 1) # type: ignore
    cv2.fillPoly(tar_mask, [tar_shift], 1) # type: ignore

    inter = cv2.bitwise_and(seg_mask, tar_mask)
    return inter, int(cv2.countNonZero(inter)), np.array([x0, y0], dtype=np.int32)

def _polygon_area_by_raster(polygon: np.ndarray) -> int:
    """
    使用栅格化方式计算多边形面积（像素点数量）
    """
    if polygon.shape[0] < 3:
        return 0

    min_xy = polygon.min(axis=0)
    max_xy = polygon.max(axis=0)

    x0 = int(np.floor(min_xy[0]))
    y0 = int(np.floor(min_xy[1]))
    x1 = int(np.ceil(max_xy[0]))
    y1 = int(np.ceil(max_xy[1]))

    w = x1 - x0 + 1
    h = y1 - y0 + 1
    if w <= 0 or h <= 0:
        return 0

    shift = np.round(polygon - np.array([x0, y0], dtype=np.int32)).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [shift], 1) # type: ignore
    return int(cv2.countNonZero(mask))

def _contour_points_from_mask(intersection_mask: np.ndarray | None, offset: np.ndarray | None) -> list[np.ndarray]:
    """
    从相交掩码提取轮廓点列表（每个轮廓一个数组）
    """
    if intersection_mask is None or intersection_mask.size == 0 or offset is None:
        return []

    inter_mask_u8 = (intersection_mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(inter_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contour_points_list: list[np.ndarray] = []
    for c in contours:
        if c is None or c.size == 0:
            continue
        contour_points = c.reshape(-1, 2) + offset
        contour_points_list.append(contour_points.astype(np.int32))

    return contour_points_list

def check_intersection_area_and_points(seg_points: np.ndarray, target_region: np.ndarray):
    """
    计算分割点与目标区域的总面积、相交面积与相交轮廓点集合

    返回:
        tuple: (分割区域总面积(像素点数量), 相交面积(像素点数量), 相交轮廓点列表[list[np.ndarray]])
    """
    if seg_points is None or len(seg_points) == 0:
        return 0, 0, []

    points = np.asarray(seg_points, dtype=np.int32).reshape(-1, 2)
    if points.size == 0:
        return 0, 0, []

    seg_area = _polygon_area_by_raster(points)

    polygon = np.asarray(target_region, dtype=np.int32).reshape(-1, 2)
    if polygon.shape[0] < 3:
        return seg_area, 0, []

    # 先用目标区域外接矩形裁剪，减少计算量
    min_xy = polygon.min(axis=0)
    max_xy = polygon.max(axis=0)
    in_bbox = (
        (points[:, 0] >= min_xy[0]) & (points[:, 0] <= max_xy[0]) &
        (points[:, 1] >= min_xy[1]) & (points[:, 1] <= max_xy[1])
    )
    if not np.any(in_bbox):
        return seg_area, 0, []

    intersection_mask, intersection_area, offset = _intersection_mask_by_raster(points, polygon)
    if intersection_mask is None or intersection_area == 0:
        return seg_area, 0, []

    contour_points_list = _contour_points_from_mask(intersection_mask, offset)
    if not contour_points_list:
        return seg_area, 0, []

    return seg_area, intersection_area, contour_points_list

def check_intersection_and_get_max_y_point(seg_points: np.ndarray, target_region: np.ndarray)-> tuple[bool, np.ndarray | None, int | None, int, int, list[np.ndarray]]:
    """
    检查分割区域是否与目标区域相交，并返回相交的y值最大点（最下方的点）
    
    参数:
        seg_points: 分割区域点数组，形状为[n, 2]
        target_region: 目标区域点数组，形状为[m, 2]
        
    返回:
        tuple: (是否相交, y值最大点坐标, 最大y值, 相交区域面积(像素点数量), 相交轮廓点列表[list[np.ndarray]])
    """
    if seg_points is None or len(seg_points) == 0:
        return False, None, None, 0, 0, []

    points = np.asarray(seg_points, dtype=np.int32).reshape(-1, 2)
    if points.size == 0:
        return False, None, None, 0, 0, []

    seg_area = _polygon_area_by_raster(points)

    polygon = np.asarray(target_region, dtype=np.int32).reshape(-1, 2)
    if polygon.shape[0] < 3:
        return False, None, None, seg_area, 0, []

    min_xy = polygon.min(axis=0)
    max_xy = polygon.max(axis=0)
    in_bbox = (
        (points[:, 0] >= min_xy[0]) & (points[:, 0] <= max_xy[0]) &
        (points[:, 1] >= min_xy[1]) & (points[:, 1] <= max_xy[1])
    )
    if not np.any(in_bbox):
        return False, None, None, seg_area, 0, []

    intersection_mask, intersection_area, offset = _intersection_mask_by_raster(points, polygon)
    if intersection_mask is None or intersection_area == 0:
        return False, None, None, seg_area, 0, []

    contour_points_list = _contour_points_from_mask(intersection_mask, offset)
    if not contour_points_list:
        return False, None, None, seg_area, 0, []

    max_y_point = None
    max_y = None
    for contour_points in contour_points_list:
        if contour_points.size == 0:
            continue
        idx = int(np.argmax(contour_points[:, 1]))
        candidate = contour_points[idx]
        if max_y is None or candidate[1] > max_y:
            max_y = int(candidate[1])
            max_y_point = candidate

    if max_y_point is None or max_y is None:
        return False, None, None, seg_area, 0, []

    return True, max_y_point, max_y, seg_area, intersection_area, contour_points_list


def check_intersection_and_get_max_x_point(seg_points: np.ndarray, target_region: np.ndarray)-> tuple[bool, np.ndarray | None, int | None, int, int, list[np.ndarray]]:
    """
    检查分割区域是否与目标区域相交，并返回相交的x值最大点（最右方的点）
    
    参数:
        seg_points: 分割区域点数组，形状为[n, 2]
        target_region: 目标区域点数组，形状为[m, 2]
        
    返回:
        tuple: (是否相交, x值最大点坐标, 最大x值, 相交区域面积(像素点数量), 相交轮廓点列表[list[np.ndarray]])
    """
    if seg_points is None or len(seg_points) == 0:
        return False, None, None, 0, 0, []

    points = np.asarray(seg_points, dtype=np.int32).reshape(-1, 2)
    if points.size == 0:
        return False, None, None, 0, 0, []

    seg_area = _polygon_area_by_raster(points)

    polygon = np.asarray(target_region, dtype=np.int32).reshape(-1, 2)
    if polygon.shape[0] < 3:
        return False, None, None, seg_area, 0, []

    min_xy = polygon.min(axis=0)
    max_xy = polygon.max(axis=0)
    in_bbox = (
        (points[:, 0] >= min_xy[0]) & (points[:, 0] <= max_xy[0]) &
        (points[:, 1] >= min_xy[1]) & (points[:, 1] <= max_xy[1])
    )
    if not np.any(in_bbox):
        return False, None, None, seg_area, 0, []

    intersection_mask, intersection_area, offset = _intersection_mask_by_raster(points, polygon)
    if intersection_mask is None or intersection_area == 0:
        return False, None, None, seg_area, 0, []

    contour_points_list = _contour_points_from_mask(intersection_mask, offset)
    if not contour_points_list:
        return False, None, None, seg_area, 0, []

    max_x_point = None
    max_x = None
    for contour_points in contour_points_list:
        if contour_points.size == 0:
            continue
        idx = int(np.argmax(contour_points[:, 0]))
        candidate = contour_points[idx]
        if max_x is None or candidate[0] > max_x:
            max_x = int(candidate[0])
            max_x_point = candidate

    if max_x_point is None or max_x is None:
        return False, None, None, seg_area, 0, []

    return True, max_x_point, max_x, seg_area, intersection_area, contour_points_list


def check_intersection_and_get_min_x_point(seg_points: np.ndarray, target_region: np.ndarray)-> tuple[bool, np.ndarray | None, int | None, int, int, list[np.ndarray]]:
    """
    检查分割区域是否与目标区域相交，并返回相交的x值最小点（最左方的点）
    
    参数:
        seg_points: 分割区域点数组，形状为[n, 2]
        target_region: 目标区域点数组，形状为[m, 2]
        
    返回:
        tuple: (是否相交, x值最小点坐标, 最小x值, 相交区域面积(像素点数量), 相交轮廓点列表[list[np.ndarray]])
    """
    if seg_points is None or len(seg_points) == 0:
        return False, None, None, 0, 0, []

    points = np.asarray(seg_points, dtype=np.int32).reshape(-1, 2)
    if points.size == 0:
        return False, None, None, 0, 0, []

    seg_area = _polygon_area_by_raster(points)

    polygon = np.asarray(target_region, dtype=np.int32).reshape(-1, 2)
    if polygon.shape[0] < 3:
        return False, None, None, seg_area, 0, []

    min_xy = polygon.min(axis=0)
    max_xy = polygon.max(axis=0)
    in_bbox = (
        (points[:, 0] >= min_xy[0]) & (points[:, 0] <= max_xy[0]) &
        (points[:, 1] >= min_xy[1]) & (points[:, 1] <= max_xy[1])
    )
    if not np.any(in_bbox):
        return False, None, None, seg_area, 0, []

    intersection_mask, intersection_area, offset = _intersection_mask_by_raster(points, polygon)
    if intersection_mask is None or intersection_area == 0:
        return False, None, None, seg_area, 0, []

    contour_points_list = _contour_points_from_mask(intersection_mask, offset)
    if not contour_points_list:
        return False, None, None, seg_area, 0, []

    min_x_point = None
    min_x = None
    for contour_points in contour_points_list:
        if contour_points.size == 0:
            continue
        idx = int(np.argmin(contour_points[:, 0]))
        candidate = contour_points[idx]
        if min_x is None or candidate[0] < min_x:
            min_x = int(candidate[0])
            min_x_point = candidate

    if min_x_point is None or min_x is None:
        return False, None, None, seg_area, 0, []

    return True, min_x_point, min_x, seg_area, intersection_area, contour_points_list