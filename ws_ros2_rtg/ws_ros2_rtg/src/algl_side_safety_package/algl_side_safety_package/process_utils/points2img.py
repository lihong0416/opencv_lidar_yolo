import numpy as np
import cv2
import copy
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.algl_utils.ImageProcess import CAM_CONFIG

class Points2Img(object):
    def __init__(self) -> None:
        self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()

    def process_point2img(self, device_id: int, image, trans_points: np.ndarray, color_mode=True):
        if trans_points.size == 0:
            return image.copy()
        depths = trans_points[:, 2]  # 获取每个点的深度值
        # 2. 将点云投影到图像平面
        # 确保数据为连续的 float64 或 float32
        map_deviceid = {14:"25", 15:"26", 16:"27", 17:"28"}
        cam_matrix = CAM_CONFIG.CAMERA_INTRINSICS[map_deviceid[device_id]]['matrix']
        dist = CAM_CONFIG.CAMERA_INTRINSICS[map_deviceid[device_id]]['dist_coeffs']
        cam_points = np.ascontiguousarray(trans_points.astype(np.float32, copy=False))
        pixel_coords, _ = cv2.projectPoints(
            cam_points,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            cam_matrix.astype(np.float64),
            dist.astype(np.float64),
        )
        pixel_coords = pixel_coords.squeeze()

        if color_mode:
            # 归一化深度值用于颜色映射
            min_depth, max_depth = np.min(depths), np.max(depths)
            if max_depth - min_depth <= 1e-6:
                normalized_depths = np.zeros_like(depths, dtype=np.uint8)
            else:
                normalized_depths = ((depths - min_depth) / (max_depth - min_depth) * 255).astype(np.uint8)
        else:
            normalized_depths = np.full(len(depths), 255, dtype=np.uint8)          
        # # 应用颜色
        color_map = cv2.applyColorMap(normalized_depths, cv2.COLORMAP_JET)
        color_map = color_map.squeeze()
        # #  绘制点
        xy_coords = pixel_coords[:, :2].astype(np.int32)
        h, w = image.shape[:2]
        mask = (xy_coords[:, 0] >= 0) & (xy_coords[:, 0] < w) & \
           (xy_coords[:, 1] >= 0) & (xy_coords[:, 1] < h)
        valid_coords = xy_coords[mask]
        valid_colors = color_map[mask]
        # vis_image = np.ones((h, w, 3), dtype=np.uint8)*255
        vis_image = copy.deepcopy(image)
        vis_image[valid_coords[:, 1], valid_coords[:, 0]] = valid_colors

        # # 用时长但可视化效果好
        # vis_image = copy.deepcopy(image)
        # h, w = image.shape[:2]
        # for i, pt in enumerate(pixel_coords):
        #     x, y = int(pt[0]), int(pt[1])
        #     if 0 <= x < w and 0 <= y < h:  # 确保点在图像范围内
        #         color = tuple(map(int, color_map[i]))
        #         cv2.circle(vis_image, (x, y), 3, color, -1)

        return vis_image

    def _transform_points(self, points, matrix):
        # 假设points是N x 3的numpy数组
        num_points = points.shape[0]
        # 添加一列1以进行齐次坐标变换
        points_homogeneous = np.hstack((points, np.ones((num_points, 1))))
        # 应用变换矩阵
        transformed_points = points_homogeneous @ matrix.T
        # 返回连续的 float64 数组，以兼容 OpenCV 要求
        return np.ascontiguousarray(transformed_points[:, :3].astype(np.float64, copy=False))
    
    def _transform_points2(self, points, matrix):
        """
        更高效的点云变换实现，此方法较_transform_points在大规模点云处理时性能更优
        25hz 10w pts处理cpu从2550%降到50%
        """
        # 假设matrix是4x4变换矩阵，points是Nx3数组
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        # 直接计算变换后的坐标（避免临时数组）
        x_out = matrix[0,0] * x + matrix[0,1] * y + matrix[0,2] * z + matrix[0,3]
        y_out = matrix[1,0] * x + matrix[1,1] * y + matrix[1,2] * z + matrix[1,3]
        z_out = matrix[2,0] * x + matrix[2,1] * y + matrix[2,2] * z + matrix[2,3]
        # 合并结果并确保内存连续
        transformed = np.stack([x_out, y_out, z_out], axis=1).astype(np.float64, copy=False)
        return np.ascontiguousarray(transformed)

    def _crop_point(self, device_id: int, points: np.ndarray):
        # device id = [14/15/16/17]
        extrinsic_matrix = self.ALGL_CONFIG.POINTS_IMG_TRANSFORM_MATRICES[device_id]
        trans_points = self._transform_points2(points, extrinsic_matrix)
        # 过滤掉在相机后方或深度无效的点（z <= 0）
        valid_mask = np.isfinite(trans_points[:, 2]) \
            & (trans_points[:, 2]>0.2) & (trans_points[:, 2]<5.0)  \
            & (trans_points[:, 1]<0.4) & (trans_points[:, 0]<2.5) & (trans_points[:, 0]>-2.5)
        trans_points = trans_points[valid_mask]

        return trans_points
    
    def get_points_in_box(self, device_id, points, box):
        '''
        取出图片像素box内对应的点云点
        '''
        map_deviceid = {14:"25", 15:"26", 16:"27", 17:"28"}
        cam_matrix = CAM_CONFIG.CAMERA_INTRINSICS[map_deviceid[device_id]]['matrix']
        dist = CAM_CONFIG.CAMERA_INTRINSICS[map_deviceid[device_id]]['dist_coeffs']
        cam_points = np.ascontiguousarray(points.astype(np.float32, copy=False))
        pixel_coords, _ = cv2.projectPoints(
            cam_points,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            cam_matrix.astype(np.float64),
            dist.astype(np.float64),
        )
        pixel_coords = pixel_coords.squeeze()
        valid_mask = np.isfinite(cam_points[:, 2]) & (cam_points[:, 2] > 0)
        
        # 3. 筛选在图像边界内的点 TODO 判断距离
        x_min, y_min, x_max, y_max = box
        in_box_mask = (
            (pixel_coords[:, 0] >= x_min)
            & (pixel_coords[:, 0] <= x_max)
            & (pixel_coords[:, 1] >= y_min)
            & (pixel_coords[:, 1] <= y_max)
        )

        # 4. 映射回原始点云索引并返回点与像素坐标
        valid_indices = np.nonzero(valid_mask)[0]
        in_valid_indices = valid_indices[in_box_mask]
        in_box_points = points[in_valid_indices]
        in_box_pixels = pixel_coords[in_box_mask]

        return in_box_points, in_box_pixels
