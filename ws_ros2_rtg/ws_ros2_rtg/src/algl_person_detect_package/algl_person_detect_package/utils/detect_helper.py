
import cv2

from algl_person_detect_package.utils.enum import PersonDetectStatus

from algl_person_detect_package.data import DetectBox
import numpy as np
from regex import F


def get_line_point_x(polyline_points, y):
    """
    根据给定的y坐标, 在折线上找到对应的x坐标
    Args:
        polyline_points: 折线上的点列表，格式为[(x0, y0), (x1, y1), ...]
        y: 要查询的y坐标
    Returns:
        int: 对应的x坐标，如果未找到则返回-1
    """
    x = -1
    n = len(polyline_points)
    for i in range(n - 1):
        x0, y0 = polyline_points[i]
        x1, y1 = polyline_points[i + 1]
        y_min = min(y0, y1)
        y_max = max(y0, y1)
        if y_min <= y <= y_max:
            # 使用线性插值计算x坐标
            x = x0 + (x1 - x0) * (y - y0) / (y1 - y0)
    return int(x)

def draw_person_detect_box(
    image, class_name, cls_score, detect_box: DetectBox, person_detect_status: PersonDetectStatus, avg_movement, total_distance
):
    """
    绘制人员检测信息（简化版：只保留检测模型结果）
    PARAMS:
        image: 图像
        class_name: 分类名称（暂时屏蔽，不再使用）
        detect_box: 检测框信息
        person_detect_status: 人员检测状态（暂时屏蔽，不再使用）
        avg_movement: 平均移动距离（暂时屏蔽，不再使用）
        total_distance: 总移动距离（暂时屏蔽，不再使用）
    returns:
        None
    """
    # 使用统一的颜色绘制检测框（绿色）
    color = (0, 255, 0)  # 绿色

    x1, y1, x2, y2 = map(int, detect_box.box)

    # 暂时屏蔽状态判断和分类信息
    # match person_detect_status:
    #     case PersonDetectStatus.STATIC:
    #         color = color_list[2]  # 蓝色
    #         status_text = "STATIC"
    #     case PersonDetectStatus.INTERNAL:
    #         color = color_list[0]  # 红色
    #         status_text = "MOVING_IN"
    #     case _:
    #         color = color_list[1]  # 黄色
    #         status_text = "OUTSIDE"

    # 只显示检测模型的结果：类别名称和置信度
    det_list = ['person', 'traffic_cones', 'other']
    class_id = detect_box.class_id
    conf = detect_box.confidence
    det_content = det_list[class_id] + ': ' + f'{conf:.3f}'
    
    # 暂时屏蔽分类信息、追踪ID、状态和移动距离
    # cls_content = f"{class_name}: {cls_score:.3f} ({status_text})"
    # move_content = f'avg_movement: {avg_movement:.2f}: total_distance: {total_distance:.2f}'
    
    # 绘制检测框和标签（只显示检测结果）
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)
    cv2.putText(image, det_content, (x1, y1 - 5), cv2.FONT_HERSHEY_COMPLEX, 0.7, color, thickness=2)
    
    # 暂时屏蔽分类信息和移动距离显示
    # cv2.putText(image, cls_content, (x1, y1 - 5), cv2.FONT_HERSHEY_COMPLEX, 0.7, color, thickness=2,)
    # cv2.putText(image, move_content, (int(x1), int(y2)+10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness=2)

def draw_detect_area(camera_id, img, detect_area, has_person, is_draw_invasion_zones=False):
    """
    绘制检测区域边界，包括入侵检测区域
    绘制无人员检测标签
    """
    # 无论是否检测到人，都要绘制检测区域边界
    if detect_area is not None and len(detect_area) > 0:
        # 转换为整数坐标
        detect_area_int = np.array(detect_area, dtype=np.int32)
        cv2.polylines(img, [detect_area_int], True, (0, 255, 0), 3)

        if is_draw_invasion_zones:
            # 绘制入侵检测区域（50-200像素的回型区域）
            draw_invasion_zones(img, detect_area_int, camera_id)

    # 如果没有检测到人，添加"无人员检测"的标签
    if not has_person:
        cv2.putText(
            img,
            "No Person Detected",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

def draw_invasion_zones(img, detect_area, area_code):
    """
    绘制入侵检测区域（50-200像素的回型区域）
    使用虚线绘制入侵检测的边界
    """
    try:
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [detect_area], (255,))
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        invasion_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        invasion_mask[(dist_transform >= 50) & (dist_transform <= 200)] = 255
        contours, _ = cv2.findContours(
            invasion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            draw_dashed_contour(
                img, contour, (255, 0, 255), 2
            )  # Purple dashed line

        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 100:
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(
                        img,
                        f"Invasion Zone {area_code}",
                        (cx - 50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 0, 255),
                        2,
                    )
    except Exception as e:
        # 异常暂时啥都不做
        pass

def draw_dashed_contour(img, contour, color, thickness):
        """
        绘制虚线轮廓
        """
        try:
            points = contour.reshape(-1, 2)
            dash_length = 10
            gap_length = 5
            for i in range(len(points)):
                start_point = tuple(points[i])
                end_point = tuple(points[(i + 1) % len(points)])
                length = np.sqrt(
                    (end_point[0] - start_point[0]) ** 2
                    + (end_point[1] - start_point[1]) ** 2
                )

                if length > 0:
                    dx = (end_point[0] - start_point[0]) / length
                    dy = (end_point[1] - start_point[1]) / length
                    current_length = 0
                    while current_length < length:
                        segment_end_length = min(current_length + dash_length, length)
                        start_x = int(start_point[0] + current_length * dx)
                        start_y = int(start_point[1] + current_length * dy)
                        end_x = int(start_point[0] + segment_end_length * dx)
                        end_y = int(start_point[1] + segment_end_length * dy)
                        cv2.line(
                            img, (start_x, start_y), (end_x, end_y), color, thickness
                        )

                        current_length += dash_length + gap_length
        except Exception as e:
            # 异常暂时啥都不做
            pass