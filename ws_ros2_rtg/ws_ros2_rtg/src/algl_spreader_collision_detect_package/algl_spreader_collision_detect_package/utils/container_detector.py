class ContainerDetector:
    def __init__(self,
                    min_x_span = 0.5,
                    container_height_roi_x=(0, 3),
                    container_height_roi_y=(-0.5, 0.5),
                    container_height_threshold=3.2):
        self.min_x_span = min_x_span
        self.container_height_roi_x = container_height_roi_x
        self.container_height_roi_y = container_height_roi_y
        self.container_height_threshold = container_height_threshold

    def _check_occlusion(self, pts):
        """
        检查点云是否被遮挡
        返回: (is_occluded, reason)
        is_occluded: True表示被遮挡，False表示正常
        reason: 遮挡原因描述
        """
        # 检查x轴方向跨度是否足够
        roi_pts = pts
        if len(roi_pts) > 0:
            x_span = abs(roi_pts[:, 0].max() - roi_pts[:, 0].min())
            if x_span < self.min_x_span:
                return True, f"x轴方向跨度不足({x_span:.3f}m < {self.min_x_span}m)"
        
        return False, "正常"
    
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
            print(f"⚠️ 点云被遮挡: {reason}")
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