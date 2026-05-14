import numpy as np

from algl_spreader_collision_detect_package.data_base import LaserDetectResult
from sklearn.cluster import DBSCAN



class AntiBowlingDetector:
    def __init__(self, angle_rad, translation9, roi_range, need_mirror=False):
        self.angle = angle_rad
        self.translation9 = translation9
        self.translation6 = (translation9[0], translation9[1] - 0.3)
        self.translation0 = (translation9[0], translation9[1] - 2)
        self.need_mirror = need_mirror
        self.roi_range = [0, -2, 3, 3]
        
        # 区域定义分开 - 小车方向（侧面）区域
        self.side_range1 = [0, 0.05, 2, 3]
        self.side_range2 = [0, -0.3, 0.19, 0.05]  
        self.side_range3 = [0.15, -0.3, 2, 0.05]
        
        # 区域定义分开 - 起升方向（向下）区域
        self.lower_range1 = [0, 0.05, 0.15, 3]
        self.lower_range2 = [0, -0.3, 0.15, 0.05] 
        self.lower_range3 = [0.15, -0.3, 2, 0.05]
        self.lower_range4 = [0, -3, 0.19, -0.3]
        
        # 区域列表（供快速访问）
        self.side_ranges = [self.side_range1, self.side_range2, self.side_range3]
        self.lower_ranges = [self.lower_range1, self.lower_range2, self.lower_range3, self.lower_range4]
    
    def _transform_pts(self, points, height_type=2):
        # 去掉吊具点云
        points = self._get_pts_in_range(points, [-0.3, -0.3, 0.3, 0.3])[1]
        
        if self.need_mirror:
            points = points.copy()
            points[:, 1] = -points[:, 1]
            
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must be of shape (N, 2)")
            
        if height_type == 0:
            tx, ty = self.translation0
        elif height_type == 1:
            tx, ty = self.translation6
        else:
            tx, ty = self.translation9
            
        c, s = np.cos(self.angle), np.sin(self.angle)
        R = np.array([[c, -s], [s, c]])
        pts = points @ R.T + np.array([tx, ty])
        
        return pts
    
    def _get_pts_in_range(self, pts, range):
        mask = (pts[:, 0] >= range[0]) & (pts[:, 0] <= range[2]) & \
               (pts[:, 1] >= range[1]) & (pts[:, 1] <= range[3])
        return pts[mask], pts[~mask]
    
    def _get_pts_range_for_side(self, pts):
        """获取点云在小车方向区域中的分布"""
        in_ranges = []
        for i, r in enumerate(self.side_ranges):
            mask = (pts[:, 0] >= r[0]) & (pts[:, 0] <= r[2]) & \
                   (pts[:, 1] >= r[1]) & (pts[:, 1] <= r[3])
            if np.any(mask):
                in_ranges.append(i + 1)  # 区域编号从1开始
        return in_ranges
    
    def _get_pts_range_for_lower(self, pts):
        """获取点云在起升方向区域中的分布"""
        in_ranges = []
        for i, r in enumerate(self.lower_ranges):
            mask = (pts[:, 0] >= r[0]) & (pts[:, 0] <= r[2]) & \
                   (pts[:, 1] >= r[1]) & (pts[:, 1] <= r[3])
            if np.any(mask):
                in_ranges.append(i + 1)  # 区域编号从1开始
        return in_ranges
    
    def _find_connected_components_dbscan(self, pts, mask, thr, min_samples=1):
        sub_pts = pts[mask]
        if sub_pts.shape[0] == 0:
            return []
        db = DBSCAN(eps=thr, min_samples=min_samples, metric='euclidean').fit(sub_pts)
        labels = db.labels_
        components = []
        for label in set(labels):
            if label == -1:
                continue
            comp = np.where(labels == label)[0].tolist()
            components.append(comp)
        return components
    
    def _is_horizontal_line(self, points, eps=0.01):
        if points.shape[0] < 2:
            return True
        y_range = np.max(points[:, 1]) - np.min(points[:, 1])
        return y_range < eps
    
    def _is_direction_consistent(self, points, eps=0.01):
        if points.shape[0] < 3:
            return True
        p0, pN = points[0], points[-1]
        d = pN - p0
        norm = np.linalg.norm(d)
        if norm < eps:
            return False
        v = points - p0
        cross = np.abs(v[:, 0] * d[1] - v[:, 1] * d[0])
        max_dist = np.max(cross) / norm
        return max_dist < eps
    
    def _is_trolley_special_case(self, device_id, trolley_pos, hoist_height):
        """判断是否是小车特殊场景（滑触线）"""
        return (
            (trolley_pos is not None) and (trolley_pos > 16) and
            (device_id == 44 or device_id == 45) and
            hoist_height is not None and hoist_height < 5.0
        )
    
    def _handle_trolley_special_case(self, device_id, components, risk_pts, hoist_height):
        """处理小车特殊场景"""
        side_limit, side_stop = 1, 0
        lower_limit = 1 if hoist_height < 3.5 else 2
        lower_stop = 0
        
        for comp in components:
            comp_pts = risk_pts[comp]
            # 使用小车方向的range1
            risk_pts_in_range1, _ = self._get_pts_in_range(comp_pts, self.side_range1)
            if risk_pts_in_range1.shape[0] > 0:
                min_x = np.min(risk_pts_in_range1[:, 0])
                if min_x <= 0.06:
                    side_stop = 1
                    break
        
        return side_limit, side_stop, lower_limit, lower_stop
    
    def _detect_trolley_risk_normal(self, comp_pts, rangelist, height_type, hoist_height, device_id):
        """通用的小车方向（侧面）风险检测 - 常规场景"""
        side_limit, side_stop = 0, 0
        
        if len(comp_pts) == 0:
            return side_limit, side_stop
            
        min_x = np.min(comp_pts[:, 0])
        max_x = np.max(comp_pts[:, 0])
        max_y = np.max(comp_pts[:, 1])
        
        # 根据检测区域判断侧面风险
        if set(rangelist) == {1}:
            # side_range1 区域的侧面逻辑
            if len(comp_pts) < 6:
                pass  # 点数太少，忽略
            elif (height_type != 0 and max_x < 0.08 and self._is_direction_consistent(comp_pts, eps=0.01)):
                pass  # 检测到本体，跳过
            elif (height_type == 0) and (max_x < 0.16) and (max_y < 1):
                print("x轴最大值:", np.max(comp_pts[:,0]), "y轴最大值:", np.max(comp_pts[:,1]), "触发了抓箱时箱角露出的特殊处理")
                pass  # 抓箱时箱角露出，不触发侧面
            elif (height_type != 0 and self._is_horizontal_line(comp_pts, eps=0.05) and min_x < 0.005):
                side_limit = 1
            #大车方向特殊处理
            elif device_id in [40,43] and min_x<=0.24:
                side_stop = 1
            elif min_x <= 0.19:
                side_stop = 1
            else:
                side_limit = 1
                
        elif set(rangelist) == {2}:
            # side_range2 单独区域，无侧面风险
            pass
            
        elif set(rangelist) == {3}:
            # side_range3 单独区域
            side_limit = 1
            
        elif set(rangelist) == {1, 2}:
            # side_range1 + side_range2
            if (height_type == 0) and (max_x < 0.16) and (max_y < 1):
                print("x轴最大值:", np.max(comp_pts[:,0]), "y轴最大值:", np.max(comp_pts[:,1]), "触发了抓箱时箱角露出的特殊处理")
                pass  # 空抓箱特殊处理，不触发侧面
            # 消除箱体自身点云在1区域与2区域临界位置的干扰，只有当它们构成水平线且x轴范围较小的时候才认为是向下减速的信号，否则认为是侧面停止+向下停止
            elif (height_type != 0 and self._is_horizontal_line(comp_pts, eps=0.05) and min_x < 0.005):
                pass  # 认为是向下减速信号，不触发侧面
            else:
                side_stop = 1
                
        elif set(rangelist) == {1, 3}:
            # side_range1 + side_range3
            if min_x <= 0.2:
                side_stop = 1
            else:
                side_limit = 1
                
        elif set(rangelist) == {2, 3}:
            # side_range2 + side_range3
            if(height_type != 0 and hoist_height is not None and hoist_height < 3.5):
                pass 
            elif (height_type != 0 and self._is_horizontal_line(comp_pts, eps=0.05) and
                  min_x < 0.01 and 0.15 < (max_x - min_x) < 0.35):
                pass  # 叠箱叠的过于偏，不触发侧面
            else:
                side_stop = 1
            
        else:
            # 其他未定义的组合
            pass

        return side_limit, side_stop
    
    def _detect_hoist_risk_normal(self, comp_pts, rangelist, height_type, hoist_height):
        """通用的起升方向（向下）风险检测 - 常规场景"""
        lower_limit, lower_stop = 0, 0
        
        if len(comp_pts) == 0:
            return lower_limit, lower_stop
            
        min_x = np.min(comp_pts[:, 0])
        max_x = np.max(comp_pts[:, 0])
        max_y = np.max(comp_pts[:, 1])
        
        # 根据检测区域判断向下风险
        if set(rangelist) == {1}:
            # lower_range1 单独区域
            if len(comp_pts) < 6:
                pass  # 点数太少，忽略
            elif (height_type != 0 and max_x < 0.08 and self._is_direction_consistent(comp_pts, eps=0.01)):
                pass  # 检测到本体，跳过
            elif (height_type == 0) and (max_x < 0.16) and (max_y < 1):
                print("x轴最大值:", np.max(comp_pts[:,0]), "y轴最大值:", np.max(comp_pts[:,1]), "触发了抓箱时箱角露出的特殊处理")
                lower_limit = 1
            else:
                lower_stop = 1
                
        elif set(rangelist) == {2}:
            # lower_range2 单独区域
            lower_limit = 1
            
        elif set(rangelist) == {3}:
            # lower_range3 单独区域，无向下风险
            pass
            
        elif set(rangelist) == {4}:
            # lower_range4 单独区域
            if max_y > -1.2:
                lower_limit = 1
            else:
                lower_limit = 2  # 轻微减速
                
        elif set(rangelist) == {1, 2}:
            # lower_range1 + lower_range2
            if (height_type == 0) and (max_x < 0.16) and (max_y < 1):
                print("x轴最大值:", np.max(comp_pts[:,0]), "y轴最大值:", np.max(comp_pts[:,1]), "触发了抓箱时箱角露出的特殊处理")
                lower_limit = 1
            # 消除箱体自身点云在1区域与2区域临界位置的干扰，只有当它们构成水平线且x轴范围较小的时候才认为是向下减速的信号，否则认为是侧面停止+向下停止
            elif (height_type != 0 and self._is_horizontal_line(comp_pts, eps=0.05) and min_x < 0.005):
                lower_limit = 1
            else:
                lower_stop = 1
                
        elif set(rangelist) == {2, 3}:
            # lower_range2 + lower_range3
            if height_type != 0 and hoist_height is not None and hoist_height < 3.5:
                lower_limit = 1
            elif (height_type != 0 and self._is_horizontal_line(comp_pts, eps=0.05) and
                  min_x < 0.01 and 0.15 < (max_x - min_x) < 0.35):
                lower_limit = 1
            else:
                lower_stop = 1
                
        elif set(rangelist) == {2, 4}:
            # lower_range2 + lower_range4
            lower_limit = 1
            
        elif set(rangelist) == {3, 4}:
            # lower_range3 + lower_range4
            if height_type != 0 and hoist_height is not None and hoist_height < 3.5:
                lower_limit = 1
            else:
                lower_stop = 1
                
        elif set(rangelist) == {1, 2, 4}:
            # lower_range1 + lower_range2 + lower_range4
            lower_stop = 1
            
        elif set(rangelist) == {2, 3, 4}:
            # lower_range2 + lower_range3 + lower_range4
            if height_type != 0 and hoist_height is not None and hoist_height < 3.5:
                lower_limit = 1
            else:
                lower_stop = 1
        
        return lower_limit, lower_stop
    
    def detect(self, device_id, points, height_type=2, hoist_height=None, trolley_pos=None) -> LaserDetectResult:
        """主检测入口"""
        transformed_pts = self._transform_pts(points, height_type)
        risk_pts = self._get_pts_in_range(transformed_pts, self.roi_range)[0]
        components = self._find_connected_components_dbscan(
            risk_pts, np.ones(risk_pts.shape[0], dtype=bool), thr=0.02, min_samples=3
        )
        
        # 初始化信号
        side_limit, side_stop = 0, 0
        lower_limit, lower_stop = 0, 0
        
        # 检查是否是滑触线特殊场景
        is_trolley_special = self._is_trolley_special_case(device_id, trolley_pos, hoist_height)
        
        # 如果是滑触线特殊场景，进行特殊处理
        if is_trolley_special:
            side_limit, side_stop, lower_limit, lower_stop = self._handle_trolley_special_case(
                device_id, components, risk_pts, hoist_height
            )
            return self._build_result(device_id, points, transformed_pts, height_type,
                                     hoist_height, side_limit, side_stop, lower_limit, lower_stop)
        
        # 常规检测：遍历连通域
        for comp in components:
            comp_pts = risk_pts[comp]
            
            # 分别获取小车方向和起升方向的区域分布
            side_rangelist = self._get_pts_range_for_side(comp_pts)
            lower_rangelist = self._get_pts_range_for_lower(comp_pts)
            
            # 使用常规检测逻辑
            s_limit, s_stop = self._detect_trolley_risk_normal(comp_pts, side_rangelist, height_type, hoist_height, device_id)
            l_limit, l_stop = self._detect_hoist_risk_normal(comp_pts, lower_rangelist, height_type, hoist_height)
            
            # 合并信号（取最大值）
            side_limit = max(side_limit, s_limit)
            side_stop = max(side_stop, s_stop)
            lower_limit = max(lower_limit, l_limit)
            lower_stop = max(lower_stop, l_stop)

            # try:
            #     if side_stop == 1:
            #         print(f"设备{device_id} 触发侧面停止，x: {np.min(comp_pts[:,0])}, y: {np.max(comp_pts[:,1])}, 箱高: {height_type}, 检测区: {side_rangelist}")
            #     if lower_stop == 1:
            #         print(f"设备{device_id} 触发向下停止，x: {np.min(comp_pts[:,0])}, y: {np.max(comp_pts[:,1])}, 箱高: {height_type}, 检测区: {lower_rangelist},当前高度:{hoist_height},")
            #     if side_limit == 1:
            #         print(f"设备{device_id} 触发侧面减速，x: {np.min(comp_pts[:,0])}, y: {np.max(comp_pts[:,1])}, 箱高: {height_type}, 检测区: {side_rangelist}")
            #     if lower_limit == 1:
            #         print(f"设备{device_id} 触发向下减速，x: {np.min(comp_pts[:,0])}, y: {np.max(comp_pts[:,1])}, 箱高: {height_type}, 检测区: {lower_rangelist},当前高度:{hoist_height},")
            # except Exception as e:
            #     pass
        
        return self._build_result(device_id, points, transformed_pts, height_type,
                                 hoist_height, side_limit, side_stop, lower_limit, lower_stop)
    
    def _build_result(self, device_id, points, transformed_pts, height_type,
                     hoist_height, side_limit, side_stop, lower_limit, lower_stop):
        """构建返回结果"""
        return LaserDetectResult(
            device_id=device_id,
            points=points,
            transformed_pts=transformed_pts,
            height_type=height_type,
            hoist_height=hoist_height if hoist_height is not None else 0,
            side_limit_signal=side_limit,
            side_stop_signal=side_stop,
            lower_limit_signal=lower_limit,
            lower_stop_signal=lower_stop
        )