import numpy as np

class ContainerDetector:
    def __init__(self,
                    min_x_span = 0.5,
                    container_height_roi_x=(0, 3),
                    container_height_roi_y=(-0.5, 0.5),
                    container_height_threshold=3.2,
                    occlusion_radius=0.12,
                    occlusion_angle_sectors=36,
                    occlusion_threshold=0.5):    
        self.min_x_span = min_x_span
        self.container_height_roi_x = container_height_roi_x
        self.container_height_roi_y = container_height_roi_y
        self.container_height_threshold = container_height_threshold
        self.occlusion_radius = occlusion_radius  # 遮挡检测半径
        self.occlusion_angle_sectors = occlusion_angle_sectors  # 将360度划分为多少个扇区
        self.occlusion_threshold = occlusion_threshold  # 遮挡阈值，超过此比例认为遮挡

    def _check_occlusion_circular(self, pts):
        """
        检查点云是否被遮挡（圆形区域检测）
        以(0,0)为圆心，半径为occlusion_radius的圆形区域内
        360度方向如果有超过threshold比例的方向有点，则判为遮挡
        返回: (is_occluded, reason, circle_points, sector_info)
        """
        # 筛选在圆形区域内的点
        distances = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
        circle_mask = distances <= self.occlusion_radius
        circle_points = pts[circle_mask]
        
        sector_info = {
            'radius': self.occlusion_radius,
            'n_sectors': self.occlusion_angle_sectors,
            'threshold': self.occlusion_threshold,
            'filled_sectors': 0,
            'filled_ratio': 0.0
        }
        
        if len(circle_points) == 0:
            return False, "圆形区域内无点，正常", circle_points, sector_info
        
        # 计算每个点的角度（0-360度）
        angles = np.arctan2(circle_points[:, 1], circle_points[:, 0])  # 返回弧度值 [-π, π]
        angles_deg = np.degrees(angles)  # 转换为度 [-180, 180]
        angles_deg = (angles_deg + 360) % 360  # 转换为 [0, 360)
        
        # 将360度划分为N个扇区
        sector_width = 360.0 / self.occlusion_angle_sectors
        sectors_filled = np.zeros(self.occlusion_angle_sectors, dtype=bool)
        
        for angle in angles_deg:
            sector_idx = int(angle // sector_width)
            if sector_idx >= self.occlusion_angle_sectors:
                sector_idx = self.occlusion_angle_sectors - 1
            sectors_filled[sector_idx] = True
        
        # 计算有点的扇区比例
        filled_sectors = np.sum(sectors_filled)
        filled_ratio = filled_sectors / self.occlusion_angle_sectors
        
        # 更新扇区信息
        sector_info['filled_sectors'] = int(filled_sectors)
        sector_info['filled_ratio'] = filled_ratio
        sector_info['is_occluded'] = filled_ratio > self.occlusion_threshold
        
        if filled_ratio > self.occlusion_threshold:
            return True, f"圆形区域(半径{self.occlusion_radius}m)内有{len(circle_points)}个点，{filled_ratio:.1%}方向有点，超过阈值{self.occlusion_threshold:.0%}", circle_points, sector_info
        
        return False, f"圆形区域内{len(circle_points)}个点，{filled_ratio:.1%}方向有点，正常", circle_points, sector_info

    def _check_occlusion(self, pts, visualize=False, save_path=None):
        """
        检查点云是否被遮挡
        返回: (is_occluded, reason)
        is_occluded: True表示被遮挡，False表示正常
        reason: 遮挡原因描述
        """
        # 使用圆形区域检测方法
        is_occluded, reason, circle_points, sector_info = self._check_occlusion_circular(pts)
        
        return is_occluded, reason
    
    def _filter_points_container_height(self, pts):
        mask = (
            (pts[:, 0] > self.container_height_roi_x[0]) & 
            (pts[:, 0] <= self.container_height_roi_x[1]) & 
            (pts[:, 1] > self.container_height_roi_y[0]) & 
            (pts[:, 1] <= self.container_height_roi_y[1]))
        filtered_pts = pts[mask]
        return filtered_pts


    def get_container_height(self, pts):
        # 第一步：遮挡检测
        is_occluded, reason = self._check_occlusion(pts)
        
        if is_occluded:
            # print(f"⚠️ 点云被遮挡: {reason}")
            # 可视化遮挡情况
            filtered_pts = self._filter_points_container_height(pts)
            return -1  # 返回-1表示遮挡
        
        filtered_pts = self._filter_points_container_height(pts)
        if len(filtered_pts) == 0: 
            return 0
        
        height = abs(filtered_pts[:, 0].max() - 0)

        if height>self.container_height_threshold:
            height = 2.9
        elif height > 2:
            height = 2.6
        else:
            height = 0

        return height