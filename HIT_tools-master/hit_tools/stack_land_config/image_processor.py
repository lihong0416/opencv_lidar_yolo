"""
独立的图像处理模块，不依赖ROS2
实现相机校正功能（包括去畸变和重新添加畸变）
"""
import cv2
import numpy as np


class ImageProcessor:
    """图像处理器，用于相机校正"""
    
    def __init__(self):
        self.maps = {}  # 存储每个相机的映射表
        self.distort_maps = {}  # 存储重新添加畸变的映射表
        
    def prepare_undistort_maps(self, cam_id, frame_shape, cam_matrix, dist_coeffs):
        """
        准备去畸变映射表（将畸变图像转换为无畸变图像）
        
        Args:
            cam_id: 相机ID (如 '15' 对应 C4)
            frame_shape: 图像形状 (h, w, c)
            cam_matrix: 相机内参矩阵 (3x3)
            dist_coeffs: 畸变系数 (1x5)
        """
        h, w = frame_shape[:2]
        map1, map2 = cv2.initUndistortRectifyMap(
            cam_matrix, dist_coeffs, None, cam_matrix, (w, h), cv2.CV_16SC2
        )
        self.maps[cam_id] = (map1, map2)
    
    def prepare_distort_maps(self, cam_id, frame_shape, cam_matrix, dist_coeffs):
        """
        准备添加畸变的映射表（将无畸变图像转换为畸变图像）
        这是去畸变的逆操作
        
        Args:
            cam_id: 相机ID
            frame_shape: 图像形状
            cam_matrix: 相机内参矩阵
            dist_coeffs: 畸变系数
        """
        h, w = frame_shape[:2]
        
        # 创建网格坐标
        # 对于每个输出像素位置(x, y)，我们需要找到它在输入图像中的位置
        # 这里我们计算：对于无畸变图像的每个点，它对应畸变图像的哪个点
        
        # 创建无畸变图像的坐标网格
        x = np.arange(w)
        y = np.arange(h)
        xx, yy = np.meshgrid(x, y)
        
        # 将像素坐标转换为归一化相机坐标
        fx = cam_matrix[0, 0]
        fy = cam_matrix[1, 1]
        cx = cam_matrix[0, 2]
        cy = cam_matrix[1, 2]
        
        # 归一化坐标 (无畸变)
        x_normalized = (xx - cx) / fx
        y_normalized = (yy - cy) / fy
        
        # 应用畸变模型
        r2 = x_normalized**2 + y_normalized**2
        r4 = r2**2
        r6 = r2 * r4
        
        # 获取畸变系数
        d = dist_coeffs.flatten()
        k1 = d[0] if len(d) > 0 else 0
        k2 = d[1] if len(d) > 1 else 0
        p1 = d[2] if len(d) > 2 else 0
        p2 = d[3] if len(d) > 3 else 0
        k3 = d[4] if len(d) > 4 else 0
        
        # 径向畸变
        radial = 1 + k1 * r2 + k2 * r4 + k3 * r6
        
        # 切向畸变
        x_tangential = 2 * p1 * x_normalized * y_normalized + p2 * (r2 + 2 * x_normalized**2)
        y_tangential = p1 * (r2 + 2 * y_normalized**2) + 2 * p2 * x_normalized * y_normalized
        
        # 畸变后的归一化坐标
        x_distorted = x_normalized * radial + x_tangential
        y_distorted = y_normalized * radial + y_tangential
        
        # 转换回像素坐标
        map_x = (x_distorted * fx + cx).astype(np.float32)
        map_y = (y_distorted * fy + cy).astype(np.float32)
        
        self.distort_maps[cam_id] = (map_x, map_y)
        
    def undistort_frame(self, img, cam_id, cam_matrix, dist_coeffs):
        """
        去畸变（将畸变图像转换为无畸变图像）
        
        Args:
            img: 输入图像 (numpy array)
            cam_id: 相机ID
            cam_matrix: 相机内参矩阵
            dist_coeffs: 畸变系数
            
        Returns:
            去畸变后的图像
        """
        if cam_id not in self.maps:
            self.prepare_undistort_maps(cam_id, img.shape, cam_matrix, dist_coeffs)
            
        map1, map2 = self.maps[cam_id]
        img_undistorted = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
        
        return np.ascontiguousarray(img_undistorted)
    
    def redistort_frame(self, img, cam_id, cam_matrix, dist_coeffs):
        """
        重新添加畸变（将无畸变图像转换为畸变图像）
        这是去畸变的逆操作，用于处理已经去畸变的图像
        
        Args:
            img: 输入的无畸变图像 (numpy array)
            cam_id: 相机ID
            cam_matrix: 相机内参矩阵
            dist_coeffs: 畸变系数
            
        Returns:
            重新添加畸变后的图像
        """
        if cam_id not in self.distort_maps:
            self.prepare_distort_maps(cam_id, img.shape, cam_matrix, dist_coeffs)
            
        map_x, map_y = self.distort_maps[cam_id]
        img_distorted = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR)
        
        return np.ascontiguousarray(img_distorted)
    
    def clear_maps(self):
        """清除所有映射表"""
        self.maps.clear()
        self.distort_maps.clear()