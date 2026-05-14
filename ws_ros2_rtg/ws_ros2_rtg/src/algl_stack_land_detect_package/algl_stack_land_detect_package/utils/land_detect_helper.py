
import math
import cv2
import numpy as np
from algorithms_package.algl_utils.config_util import get_algl_config

ALGL_Side_Safety_Config = get_algl_config()

def color_distance(c1, c2):
    return np.linalg.norm(c1 - c2)

def region_mean_color(img):
    return np.mean(img.reshape(-1, 3), axis=0)

def find_best_yellow_pair(regions, pairs, w1=0.6, w2=0.4):
    """
    在给定的区域对中，找到最符合黄色特征的区域对。
    评分标准包括：
    1. 每个区域与黄色的颜色距离（越小越好）
    2. 两个区域之间的颜色距离（越大越好）
    综合得分 = - (w1 * (d_i + d_j) + w  2 * d_ij)
    """
    yellow = np.array([0, 255, 255], dtype=np.float32)
    means = [region_mean_color(r.astype(np.float32)) for r in regions]

    best_pair = None
    best_score = -np.inf

    for (i, j) in pairs:
        d_i = color_distance(means[i], yellow)
        d_j = color_distance(means[j], yellow)
        d_ij = color_distance(means[i], means[j])

        # 综合得分：越大越好
        score = - (w1 * (d_i + d_j) + w2 * d_ij)

        #print(f"pair({i}, {j}): "
        #      f"d_i={d_i:.1f}, d_j={d_j:.1f}, d_ij={d_ij:.1f}, score={score:.1f}")

        if score > best_score:
            best_score = score
            best_pair = (i, j)

    return best_pair, best_score

def cls_box_lane_crop(img):
    """
    对裁剪的箱角线图像进行分类，判断其属于哪种箱角线类型。
    返回值：
    - 'LU', score: 右下箱角线
    - 'LD', score: 右上箱角线
    - 'RU', score: 左下箱角线
    - 'RD', score: 左上箱角线
    - None: 无法分类
    """
    h,w,_ = img.shape

    h1 = int(h/10)
    h2 = 9*h1
    w1 = int(w/10)
    w2 = 9*w1

    img1 = img[int(0.5*h1):h1,:,:]
    img2 = img[h2:h2+int(0.5*h1),:,:]
    img3 = img[:,int(0.5*w1):w1,:]
    img4 = img[:,w2:int(0.5*w1)+w2,:]

    regions = [img1,img2,img3,img4]
    pairs = [(0, 2), (0, 3), (1, 2), (1, 3)]

    best_pair, score = find_best_yellow_pair(regions, pairs, w1=0.6, w2=0.4)
    # print(f"\n最符合条件的pair是: {best_pair}, 综合得分: {score:.2f}")

    if best_pair is None:
        return None

    if best_pair[0]==0 and best_pair[1]==2:
        return 'LU', score
    elif best_pair[0]==1 and best_pair[1]==2:
        return 'LD', score
    elif best_pair[0]==0 and best_pair[1]==3:
        return 'RU', score
    elif best_pair[0]==1 and best_pair[1]==3:
        return 'RD', score
    
    return None

def cls_box_lane(img, boxses):
    """
    对图片中检测到的有效Boxses进行分类，判断其属于哪种箱角线类型。
    返回值：
    - list of (cls_corner, rectangle, score)
      cls_corner: 'LU', 'LD', 'RU', 'RD'
      rectangle: (x1, y1, x2, y2)
      score: 置信度"""
    lane_crop_results = []

    for x1, y1, x2, y2, score, cls_id in boxses:
        if cls_id != 0:  # 只处理箱角线类别
            continue

        x1, y1, x2, y2 = map(int,(x1, y1, x2, y2))
        crop_img = img[y1:y2, x1:x2]

        cls_result = cls_box_lane_crop(crop_img)
        if cls_result is None:
            continue
        
        cls_corner, score = cls_result
        lane_crop_results.append((cls_corner, (x1, y1, x2, y2), score))

    return lane_crop_results

def get_land_corner(target_corner, rectangle):
    """
    根据目标箱角类型和矩形框，计算箱角线的具体角点坐标。
    返回值：
    - (x, y): 箱角线的角点坐标
    """
    x1, y1, x2, y2 = rectangle
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    w, h = abs(x2 - x1), abs(y2 - y1)

    line_corner = None
    match target_corner:
        case "LU":
            # 右下
            line_corner_x = int(cx - w / 2)
            line_corner_y = int(cy - (h / 2))
            line_corner = tuple([line_corner_x, line_corner_y])
        case "LD":
            # 右上
            line_corner_x = int(cx - w / 2)
            line_corner_y = int(cy + (h / 2))
            line_corner = tuple([line_corner_x, line_corner_y])
        case "RU":
            # 左下
            line_corner_x = int(cx + w / 2)
            line_corner_y = int(cy - (h / 2))
            line_corner = tuple([line_corner_x, line_corner_y])
        case "RD":
            # 左上
            line_corner_x = int(cx + w / 2)
            line_corner_y = int(cy + (h / 2))
            line_corner = tuple([line_corner_x, line_corner_y])

    return line_corner

def get_lock_corner(target_corner, line_corner, lock_res_lst, spreader_20_tag):
    """
    根据目标箱角类型和箱角线角点，计算锁孔的具体角点坐标。
    返回值：
    - (x, y): 锁孔的角点坐标
    """
    lock_corner = None
    # 0929 添加 ：
    # 如果漏识别导致位置偏移过大，不返回该相机的箱角
    if line_corner is not None and ALGL_Side_Safety_Config.LINE_DETECT_CONFIG is not None:
        dist_thres = ALGL_Side_Safety_Config.LINE_DETECT_CONFIG.DISTANCE_THRESHOLD
        offset_point = ALGL_Side_Safety_Config.LINE_DETECT_CONFIG.OFFSET_CONFIG.get(target_corner, [0,0])
        point_x = offset_point[0]
        point_y = offset_point[1]

        distance = math.sqrt((point_x-line_corner[0])**2 + (point_y-line_corner[1])**2)

        if distance > dist_thres:
            # print(f"offset_point: ({point_x}, {point_y}), distance: {distance:.2f}, dist_thres: {dist_thres}")
            line_corner = None

    # 0918 ： 锁孔的逻辑未做任何改动
    if target_corner == 'LU':
        # 锁孔置信度从大到小排序
        if len(lock_res_lst) > 0:
            sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
            lock_pos = sorted_lock_res_lst[0]
            lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
            lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
            lock_corner = tuple([lock_corner_x, lock_corner_y])

    elif target_corner == 'LD':
        # 锁孔置信度从大到小排序
        if len(lock_res_lst) > 0:
            sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
            lock_pos = sorted_lock_res_lst[0]
            lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
            lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
            lock_corner = tuple([lock_corner_x, lock_corner_y])

    elif target_corner == 'RU':
        # 锁孔置信度从大到小排序
        if len(lock_res_lst) > 0:
            sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
            lock_pos = sorted_lock_res_lst[0]
            lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
            lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
            lock_corner = tuple([lock_corner_x, lock_corner_y])

    elif target_corner == 'RD':
        # 锁孔置信度从大到小排序
        if len(lock_res_lst) > 0:
            sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
            lock_pos = sorted_lock_res_lst[0]
            lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
            lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
            lock_corner = tuple([lock_corner_x, lock_corner_y])
            # print(cam_id, lock_res_lst, sorted_lock_res_lst, lock_corner)

    return lock_corner

def find_land_corner(img, boxes, target_corner: str, spreader_20_tag: bool):
    """
    在给定的检测框中，找到指定箱角的箱角线和锁孔位置。
    参数：
    - img: 输入图像
    - boxes: 检测到的框列表，每个框格式为 (x1, y1, x2, y2, score, cls_id)
    - target_corner: 目标箱角类型，'LU', 'LD', 'RU', 'RD'
    - spreader_20_tag: 是否为20尺箱标志
    返回值：
    - None | (cls_corner, rectangle, line_corner, lock_corner): 箱角线和锁孔的角点坐标
    """
    line_res_lst = []
    lock_res_lst = []
    target = None

    # 模型会识别 0: 箱角线 box_lane    1 : 锁孔 locks   2 : 箱角线区域 target
    for x1, y1, x2, y2, score, cls_id in boxes:
        # {0: 'box_lane', 1: 'locks', 2: 'target'}
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        if cls_id == 1:  # 'locks':
            lock_res_lst.append([cx, cy, w, h, score])
        elif cls_id == 0:  # 'box_lane':
            if score > 0.85:
                line_res_lst.append([cx, cy, w, h, score])
        elif cls_id == 2:  # 'target':
            # TODO 判断target在roi范围
            if score > 0.85:
                target = [cx, cy, w, h, score]

    # if target == None:
    #     print("no target detected")
    #     return
    
    # 识别到箱角线，进行箱角线分类，没有则返回 None
    cls_results = cls_box_lane(img, boxes)
    if len(cls_results) == 0:
        return None
    
    # 筛选出目标箱角的分类结果，没有则返回 None（过滤了阈值小于-210的）
    target_cls_results = [item for item in cls_results if item[0]==target_corner and item[2]>-210]
    if len(target_cls_results) == 0:
        return None
    
    # 选择置信度最高的结果作为最终结果
    cls_corner, rectangle, score = max(target_cls_results, key=lambda x: x[2])

    # 计算箱角线的具体角点坐标
    line_corner = get_land_corner(cls_corner, rectangle)
    if line_corner == None:
        return None
    
    # 计算锁孔的具体角点坐标，保持原来的逻辑没有变化
    lock_corner = get_lock_corner(cls_corner, line_corner, lock_res_lst, spreader_20_tag)

    return cls_corner, rectangle, line_corner, lock_corner

    
    