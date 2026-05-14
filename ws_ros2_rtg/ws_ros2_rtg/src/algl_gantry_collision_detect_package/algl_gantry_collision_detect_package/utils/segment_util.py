import numpy as np

def is_point_in_polygon(point, polygon):
    """判断点是否在多边形内"""
    x, y = point
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside

def polygon_area(polygon):
    """计算多边形面积"""
    if len(polygon) < 3:
        return 0.0
    
    area = 0.0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    
    return abs(area) / 2.0

def polygon_intersection_area(poly1, poly2):
    """
    计算两个多边形的相交面积
    使用简单的像素化方法来近似计算相交面积
    """
    # 如果多边形点太少，直接返回0
    if len(poly1) < 3 or len(poly2) < 3:
        return 0.0
    
    # 找到两个多边形的边界框
    all_points = np.vstack([poly1, poly2])
    x_min, y_min = np.min(all_points, axis=0)
    x_max, y_max = np.max(all_points, axis=0)
    
    # 创建采样网格
    grid_size = 10  # 网格大小，可以根据精度需求调整
    x_range = np.arange(x_min, x_max, grid_size)
    y_range = np.arange(y_min, y_max, grid_size)
    
    # 如果范围太小，调整网格大小
    if len(x_range) < 2 or len(y_range) < 2:
        grid_size = 1
        x_range = np.arange(x_min, x_max, grid_size)
        y_range = np.arange(y_min, y_max, grid_size)
        if len(x_range) < 2 or len(y_range) < 2:
            return 0.0
    
    # 采样点
    intersection_count = 0
    total_count = 0
    
    for x in x_range:
        for y in y_range:
            # 检查点是否在两个多边形内
            in_poly1 = is_point_in_polygon([x, y], poly1)
            in_poly2 = is_point_in_polygon([x, y], poly2)
            
            if in_poly1 and in_poly2:
                intersection_count += 1
            total_count += 1
    
    # 如果没有任何相交点，返回0
    if total_count == 0 or intersection_count == 0:
        return 0.0
    
    # 估算相交面积
    sample_ratio = intersection_count / total_count
    bbox_area = (x_max - x_min) * (y_max - y_min)
    estimated_area = bbox_area * sample_ratio
    
    return estimated_area

def check_intersection_and_get_max_y_point(seg_points, target_region, area_threshold=20000):
    """
    检查分割区域是否与目标区域相交，并返回相交的y值最大点（最下方的点）
    
    参数:
        seg_points: 分割区域点数组，形状为[n, 2]
        target_region: 目标区域点数组，形状为[m, 2]
        area_threshold: 面积阈值，默认20000
        
    返回:
        tuple: (是否相交, y值最大点坐标, 最大y值, 相交面积)
    """
    if seg_points is None or len(seg_points) < 3:
        return False, None, None, 0.0
    
    # 确保seg_points是二维数组
    if seg_points.ndim == 1:
        seg_points = seg_points.reshape(-1, 2)
    
    # 存储相交的点
    intersection_points = []
    
    # 检查每个分割点是否在目标区域内
    for i in range(len(seg_points)):
        point = seg_points[i]
        if len(point) >= 2:  # 确保是二维点
            if is_point_in_polygon(point, target_region):
                intersection_points.append(point)
    
    # 如果没有相交点
    if not intersection_points:
        return False, None, None, 0.0
    
    # 计算相交面积
    intersection_area = polygon_intersection_area(seg_points, target_region)
    
    # 检查面积是否大于阈值
    if intersection_area <= area_threshold:
        return False, None, None, intersection_area
    
    # 找到y值最大的点（最下方的点）
    # 注意：y值越大表示位置越靠下
    max_y_point = max(intersection_points, key=lambda p: p[1])
    max_y = max_y_point[1]
    
    return True, max_y_point, max_y, intersection_area

def check_result_in_target_region(seg_result, target_region, area_threshold=20000):
    """
    获取分割区域在目标区域内的结果
    
    参数:
        seg_result: 分割检测结果
        target_region: 目标区域点数组，形状为[m, 2]
        area_threshold: 面积阈值，默认20000
        
    返回:
        tuple: (是否安全, y值最大点坐标, 最大y值, 最大相交面积)
    """
    truck_in_lane = False  # 标记是否有集卡在车道线内
    all_intersections = []  # 存储所有相交信息
    
    # 检查每个分割物体是否在车道线内
    for result_idx, result in enumerate(seg_result):
        if hasattr(result, 'masks') and result.masks is not None:
            for mask_idx, mask in enumerate(result.masks):
                if hasattr(mask, 'xy') and mask.xy is not None and len(mask.xy) > 0:
                    points = mask.xy[0]
                    
                    # 检查分割区域与目标区域是否相交，并获取最大y点
                    is_in, max_y_point, max_y, area = check_intersection_and_get_max_y_point(
                        points, target_region, area_threshold
                    )
                    
                    if is_in and area > area_threshold:
                        truck_in_lane = True
                        all_intersections.append({
                            'result_idx': result_idx,
                            'mask_idx': mask_idx,
                            'points': points,
                            'max_y_point': max_y_point,
                            'max_y': max_y,
                            'area': area
                        })
    
    # 如果没有符合条件的相交区域
    if not all_intersections:
        return True, None, None, 0.0
    
    # 找出全局最大y点
    global_max_y_point = None
    global_max_y = -1
    max_area = 0.0
    
    for inter in all_intersections:
        if inter['max_y'] > global_max_y:
            global_max_y = inter['max_y']
            global_max_y_point = inter['max_y_point']
            max_area = inter['area']
    
    # 返回结果：是否安全（没有集卡在车道线内为True），全局最大y点，全局最大y值，最大相交面积
    return not truck_in_lane, global_max_y_point, global_max_y, max_area