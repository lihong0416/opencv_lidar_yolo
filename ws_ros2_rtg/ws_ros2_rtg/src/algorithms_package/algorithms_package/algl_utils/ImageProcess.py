import cv2
from matplotlib.path import Path
import os
import time
import numpy as np
from datetime import datetime

SAVEROOT = "/data/rtg_pic"

from ..algl_utils.config_util import get_algl_config

CAM_CONFIG = get_algl_config("_camera_config", True)


class ImageProcess:
    def __init__(
        self,
    ) -> None:
        self.maps = {}

    def prepare_maps(self, cam, frame_shape):
        h, w = frame_shape[:2]
        cam_matrix = CAM_CONFIG.CAMERA_INTRINSICS[cam]["matrix"]
        dist = CAM_CONFIG.CAMERA_INTRINSICS[cam]["dist_coeffs"]

        # 计算一次映射表
        map1, map2 = cv2.initUndistortRectifyMap(cam_matrix, dist, None, cam_matrix, (w, h), cv2.CV_16SC2)  # type: ignore
        self.maps[cam] = (map1, map2)

    def prepare_C22_maps(self, cam, frame_shape):
        h, w = frame_shape[:2]
        cam_matrix = CAM_CONFIG.CAMERA_INTRINSICS[cam]["matrix"]
        dist_coeffs = CAM_CONFIG.CAMERA_INTRINSICS[cam]["dist_coeffs"]

        new_cam_matrix, _ = cv2.getOptimalNewCameraMatrix(
            cam_matrix, dist_coeffs, (w, h), alpha=1, centerPrincipalPoint=True
        )
        R = np.eye(3, dtype=np.float32)
        map1, map2 = cv2.initUndistortRectifyMap(cam_matrix, dist_coeffs, R, new_cam_matrix, (w, h), cv2.CV_16SC2)
        self.maps[cam] = (map1, map2)

    def rectify_frame(self, img, cam):
        if cam not in self.maps:
            if cam == "38":
                self.prepare_C22_maps(cam, img.shape)
            else:
                self.prepare_maps(cam, img.shape)

        map1, map2 = self.maps[cam]
        if cam != "38":
            img_remap = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
        else:
            img_remap = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)[335:1860, 200:3730]

        return np.ascontiguousarray(img_remap)

    def rotate_image(self, image, angle):
        # 获取图像尺寸
        (h, w) = image.shape[:2]

        # 计算旋转中心
        center = (w // 2, h // 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])

        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]

        rotated = cv2.warpAffine(image, rotation_matrix, (new_w, new_h))

        return rotated

    def is_point_in_mask(self, point, mask_points):
        """
        mask_points为多边形顶点组成的数组，(N, 2) array
        point : (float, float)，元组形式
        """
        # TODO 每次初始化的性能开销（需要节点对应相应的cam_id）
        polygon = Path(mask_points)
        flag = polygon.contains_point(point)  # 返回True或者False
        return flag

    def xywh_to_mask_points(
        self,
        xywh: list[int | float] | tuple[int, int, int, int],
        margins: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> np.ndarray:
        """
        将中心点格式的 xywh [x_center, y_center, w, h] 转为 (N, 2) 多边形顶点坐标
        顶点顺序为：左上、右上、右下、左下

        参数
        ----
        xywh : list | tuple
            [x_center, y_center, w, h]
        margins : (left, top, right, bottom)
            四个方向的冗余像素：
            - left   : 向左扩张多少像素（x_min 减少）
            - top    : 向上扩张多少像素（y_min 减少）
            - right  : 向右扩张多少像素（x_max 增加）
            - bottom : 向下扩张多少像素（y_max 增加）
        """
        if len(xywh) != 4:
            raise ValueError("xywh 必须为长度4的列表或元组 [x_center, y_center, w, h]")

        x_center, y_center, w, h = xywh
        left, top, right, bottom = margins

        # 原始边界
        x_min = x_center - w / 2
        x_max = x_center + w / 2
        y_min = y_center - h / 2
        y_max = y_center + h / 2

        # 按四个方向分别扩张
        x_min -= left
        x_max += right
        y_min -= top
        y_max += bottom

        mask_points = np.array(
            [
                [x_min, y_min],  # 左上
                [x_max, y_min],  # 右上
                [x_max, y_max],  # 右下
                [x_min, y_max],  # 左下
            ],
            dtype=float,
        )
        return mask_points

    def _save_ocr_img(self, img, result_dict, node_name, cam_id):
        """
        result_dict: ocr检测结果,img:识别所用图像,node_name:节点名称,cam_id:相机id
        return:图像存储相对路径,对应存图时间戳(用于发送消息至主控的images和timestamp)
        """
        log_dir_map = self.generate_custom_dict(node_name, [cam_id])
        log_dir = log_dir_map.get(node_name).get(cam_id)  # type: ignore

        os.makedirs(log_dir, exist_ok=True)
        timestamp = int(time.time() * 1000)
        img_pth = os.path.join(log_dir, f"{timestamp}.jpg")
        cv2.imwrite(img_pth, img)
        txt_pth = img_pth.replace(".jpg", ".txt")
        self.write_ocr_res_to_txt(result_dict, txt_pth)
        relative_img_pth = img_pth.replace(SAVEROOT, "")
        # relative_img_pth = os.path.relpath(img_pth, fixed_prefix)
        return relative_img_pth, timestamp

    def _save_yolo_img(self, obj_lst, img, node_name, cam_id):
        """
        obj_lst:yolo检测结果,img:识别所用图像,node_name:节点名称,cam_id:相机id
        return:图像存储相对路径,对应存图时间戳(用于发送消息至主控的images和timestamp)
        """
        log_dir_map = self.generate_custom_dict(node_name, [cam_id])
        log_dir = log_dir_map.get(node_name).get(cam_id)  # type: ignore
        # print(log_dir)
        os.makedirs(log_dir, exist_ok=True)
        timestamp = int(time.time() * 1000)
        img_pth = os.path.join(log_dir, f"{timestamp}.jpg")
        cv2.imwrite(img_pth, img)
        result_pth = img_pth.replace(".jpg", ".txt")
        self.write_obj_list_to_txt(obj_lst, result_pth)
        relative_img_pth = img_pth.replace(SAVEROOT, "")
        # relative_img_pth = os.path.relpath(img_pth, fixed_prefix)
        return relative_img_pth, timestamp

    def _save_normal_img(self, img, node_name, cam_id):
        log_dir_map = self.generate_custom_dict(node_name, [cam_id])
        log_dir = log_dir_map.get(node_name).get(cam_id)  # type: ignore
        os.makedirs(log_dir, exist_ok=True)
        timestamp = int(time.time() * 1000)
        img_pth = os.path.join(log_dir, f"{timestamp}.jpg")
        cv2.imwrite(img_pth, img)
        relative_img_pth = img_pth.replace(SAVEROOT, "")
        return relative_img_pth, timestamp

    def write_obj_list_to_txt(self, obj_list, save_path):
        with open(save_path, "w") as f:
            for item in obj_list:
                class_id, class_name, conf, box, rect = item
                x1, y1, x2, y2 = box
                cx, cy, w, h = rect
                f.write(f"{class_id} {class_name} {conf:.4f} {x1} {y1} {x2} {y2} {cx} {cy} {w} {h}\n")

    # def write_ocr_res_to_txt(self, res_dict, pth):
    #     fields_to_write = ['det_box', 'det_score', 'rec_str', 'rec_score']
    #     with open(pth, 'w') as f:
    #         for key in res_dict:
    #             line = f"{key}"
    #             for field in fields_to_write:
    #                 value = res_dict[key][field]
    #                 if (field.endswith('_box') or field.endswith('_str')) and value is None:
    #                     continue
    #                 elif (field.endswith('_score')) and value == 0:
    #                     continue
    #                 if isinstance(value, float):
    #                     line += f" {field}:{value:.6f}"
    #                 else:
    #                     line += f" {field}:{value}"
    #             f.write(line + "\n")
    def write_ocr_res_to_txt(self, res_dict, pth):
        fields_to_write = ["det_box", "det_score", "rec_str", "rec_score"]

        with open(pth, "w") as f:
            for key in res_dict:
                line = f"{key}"
                for field in fields_to_write:
                    value = res_dict[key].get(field, None)  # 安全地获取值
                    if value is None:
                        continue  # 如果值为空，跳过此字段
                    # 处理 det_box 或 rec_str 为 None 的情况
                    if (field.endswith("_box") or field.endswith("_str")) and value is None:
                        continue
                    elif (field.endswith("_score")) and value == 0:
                        continue
                    # 处理 det_box 和 rec_score 是列表的情况
                    if isinstance(value, list):  # 如果是列表（即多个 box 或 score）
                        for idx, sub_value in enumerate(value):
                            if isinstance(sub_value, np.ndarray):  # 如果是 numpy 数组（det_box）
                                sub_value = sub_value.tolist()  # 转换成普通的 list
                            line += f" {field}_{idx}: {sub_value}"
                    elif isinstance(value, np.ndarray):  # 如果是单个 numpy 数组（det_box）
                        line += f" {field}: {value.tolist()}"
                    else:
                        # 普通的值
                        if isinstance(value, float):
                            line += f" {field}:{value:.6f}"
                        else:
                            line += f" {field}:{value}"
                f.write(line + "\n")

    def generate_custom_dict(self, log_type: str, ids: list) -> dict:
        """
        根据 log_type 和 ids 列表，自动生成一个字典，格式与 LOG_DIR_MAP 一致

        Args:
            log_type (str): 'algl_truck_ocr_package'
            ids (list): ID 列表，如 ['22', '38']

        Returns:
            exp:
            dict:{'algl_truck_detect_package': {
            '19': '/media/dnt/2026-01-01/algl_truck_detect_package/19',
            '38': '/media/dnt/2026-01-01/algl_truck_detect_package/38',
            '99': '/media/dnt/2026-01-01/algl_truck_detect_package/99'}}
        """
        current_date = datetime.now().strftime("%Y-%m-%d")
        base_path = f"{SAVEROOT}/{current_date}/{log_type}"
        # base_path = f"/media/dnt/7f104c94-aca6-47a5-8158-4588d9c6abc6/{log_type}"
        sub_dict = {id_: f"{base_path}/{id_}" for id_ in ids}
        return {log_type: sub_dict}

    def generate_img_filename(self, node_name: str, cam_id: str, suffix: str = "") -> tuple[str, str]:
        """
        根据节点名称和相机ID生成一个图片路径，格式为：{node_name}/{cam_id}/{timestamp}_{suffix}.jpg

        Args:
            node_name (str): 节点名称
            cam_id (str): 相机ID
            suffix (str): 文件名后缀，默认为空字符串
        Returns:
            tuple: 包含生成的图片文件名和相对路径的元组
        """
        log_dir_map = self.generate_custom_dict(node_name, [cam_id])
        log_dir = log_dir_map.get(node_name).get(cam_id)  # type: ignore
        os.makedirs(log_dir, exist_ok=True)
        enter_datetime = datetime.now()
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S_%f")
        img_pth = os.path.join(log_dir, f"{time_str}_{suffix}.jpg") if suffix else os.path.join(log_dir, f"{time_str}.jpg")
        relative_img_pth = img_pth.replace(f"{SAVEROOT}/", "")
        return img_pth, relative_img_pth