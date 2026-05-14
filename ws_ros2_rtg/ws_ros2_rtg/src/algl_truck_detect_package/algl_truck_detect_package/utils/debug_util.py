import os
import traceback
import cv2
import numpy as np

from algl_truck_detect_package.data_objects import TruckGuidPosResult

from algl_truck_detect_package.data_objects import TruckGuidResult, TruckModelResult


def cn_debug_img_save(res: dict, img: np.ndarray, cam_id: str, polygon: np.ndarray, src_img: np.ndarray) -> None:
    debug_img = img.copy()
    debug_img = cv2.rectangle(debug_img, res["car_num"]["det_box"][0], res["car_num"]["det_box"][1], (128, 128, 0), 2)
    debug_img = cv2.putText(
        debug_img,
        res["car_num"]["rec_str"] + ":" + str(res["car_num"]["rec_score"])[:4],
        (20, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (128, 128, 0),
        2,
    )
    area_img = cv2.polylines(src_img, [polygon], isClosed=True, color=(0, 255, 0), thickness=2)
    save_dir = "./debug_img_save/truck_ocr"
    os.makedirs(save_dir, exist_ok=True)
    cv2.imwrite(os.path.join(save_dir, f"{cam_id}_truck_num.jpg"), debug_img)
    cv2.imwrite(os.path.join(save_dir, f"{cam_id}_truck_num_src.jpg"), area_img)


def draw_det_object(debug_img: np.ndarray, class_name: str, class_colors, part_list: list[TruckModelResult]):
    for part in part_list:
        p1p2 = part.p1p2
        key = class_name if class_name != "_20_cntr" else "20_cntr"
        color = class_colors[key]
        debug_img = cv2.rectangle(debug_img, (p1p2[0], p1p2[1]), (p1p2[2], p1p2[3]), color, 5)
        # 绘制类别名称和置信度
        debug_img = cv2.putText(
            debug_img, f"{class_name}:{part.score:.2f}", (p1p2[0], p1p2[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2
        )


def det_debug_img_save(
    img: np.ndarray, detect_polygon: np.ndarray, truck_polygon: np.ndarray, guid_pos: TruckGuidPosResult, guid_res: TruckGuidResult, class_colors, cid: str, extra_text: str | None = None, do_save: bool = True
):# -> ndarray[Any, Any] | None: 
    try:
        save_dir = f"./debug_img_save/truck_detect/"
        os.makedirs(save_dir, exist_ok=True)
        debug_img = img.copy()
        cv2.polylines(debug_img, [detect_polygon], isClosed=True, color=(0, 255, 0), thickness=2)
        cv2.polylines(debug_img, [truck_polygon], isClosed=True, color=(255, 0, 0), thickness=2)
        # 绘制检测结果
        for truck in guid_pos.car_list:
            draw_det_object(debug_img, "car", class_colors, [truck.car])
            for class_name in truck.LIST_FIELDS:
                part_list = getattr(truck, class_name)
                draw_det_object(debug_img, class_name, class_colors, part_list)

        primary_guid_pos = guid_pos.get_primary_part_position()
        if primary_guid_pos is not None:
            p1p2 = primary_guid_pos.car.p1p2
            debug_img = cv2.putText(
                debug_img, f"is_primary", (p1p2[0] - 10, p1p2[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, class_colors["car"], 2
            )

        for class_name in guid_pos.others.LIST_FIELDS:
            part_list = getattr(guid_pos.others, class_name)
            draw_det_object(debug_img, class_name, class_colors, part_list)

        height, width = debug_img.shape[:2]

        #  1=到位 2=向左 3=向右 0=不在视野中
        map_truck_move_dir = {1: "on position", 2: "left", 3: "right", 4: "no res"}
        if len(guid_res.guid_center) > 0 and (0 < guid_res.guid_center[0] < width):
            c_x = int(guid_res.guid_center[0])
            cv2.line(debug_img, (c_x, 0), (c_x, height), (0, 0, 255), thickness=3)
            cv2.putText(debug_img, f"guide_center", (c_x + 10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(
                debug_img,
                f"{map_truck_move_dir[guid_res.truck_move_direction]}: {guid_res.truck_distance}",
                (c_x + 10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        # 绘制目标引导位置
        if len(guid_res.standard_center) > 0 and 0 < guid_res.standard_center[0] < width:
            guid_c = int(guid_res.standard_center[0])
            cv2.line(debug_img, (guid_c, 0), (guid_c, height), (255, 0, 0), thickness=3)
            # 在中心线上添加标签
            cv2.putText(debug_img, f"target_center", (guid_c + 10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        if extra_text:
            draw_multiline_text(debug_img, extra_text)
        if do_save:
            cv2.imwrite(os.path.join(save_dir, f"{cid}_truck_detect.jpg"), debug_img)
        return debug_img
    except Exception as e:
        traceback.print_exc()


def draw_multiline_text(
    img,
    text: str,
    org: tuple[int, int] = (10, 30),
    font_face: int = cv2.FONT_HERSHEY_SIMPLEX,
    font_scale: float = 0.6,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    line_gap: int = 4,
    max_lines: int | None = None,
) -> None:
    """
    在图像上绘制多行文本（左上角 / 任意起点），内部按行调用 cv2.putText。

    参数:
        img        : OpenCV 图像 (numpy.ndarray)
        text       : 多行文本，内部按 '\\n' 分割
        org        : 第一行文本的“左下角”坐标 (x, y)
        font_face  : 字体，默认 FONT_HERSHEY_SIMPLEX
        font_scale : 字号
        color      : 文本颜色 (B, G, R)
        thickness  : 线宽
        line_gap   : 行间额外间距（像素），在行高基础上再加的部分
        max_lines  : 最多绘制的行数，None 表示全部画出

    返回:
        None（在原图上直接修改）
    """
    if not text:
        return

    # 按行拆分
    lines = text.split("\n")
    if max_lines is not None:
        lines = lines[:max_lines]

    x, y = org

    # 用一个字符估算行高
    # 注意: y 是“左下角”坐标，baseline 是到“底线”的距离
    sample = "Ag"
    (w, h), baseline = cv2.getTextSize(sample, font_face, font_scale, thickness)
    line_height = h + baseline + line_gap

    for i, line in enumerate(lines):
        yy = y + i * line_height
        cv2.putText(
            img,
            line,
            (x, yy),
            font_face,
            font_scale,
            color,
            thickness,
        )
