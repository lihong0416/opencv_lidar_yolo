import numpy as np

# from algl_spreader_collision_detect_package.data_base import LaserDetectResult
from sklearn.cluster import DBSCAN

# 如果在导入 algl_spreader_collision_detect_package.data_base 时失败，
# 可以创建一个虚拟的 LaserDetectResult 类

class LaserDetectResult:
    def __init__(self, device_id, points, transformed_pts, height_type, 
                 hoist_height, side_limit_signal, side_stop_signal, 
                 lower_limit_signal, lower_stop_signal):
        self.device_id = device_id
        self.points = points
        self.transformed_pts = transformed_pts
        self.height_type = height_type
        self.hoist_height = hoist_height
        self.side_limit_signal = side_limit_signal
        self.side_stop_signal = side_stop_signal
        self.lower_limit_signal = lower_limit_signal
        self.lower_stop_signal = lower_stop_signal
    
    def __repr__(self):
        return (f"LaserDetectResult(device_id={self.device_id}, "
                f"side_limit={self.side_limit_signal}, "
                f"side_stop={self.side_stop_signal}, "
                f"lower_limit={self.lower_limit_signal}, "
                f"lower_stop={self.lower_stop_signal})")


class AntiBowlingDetector:
    def __init__(self, 
                angle_rad, 
                translation9, 
                roi_range,
                need_mirror=False):
        """
         __init__ 的 Docstring

        :param self: 
        :param translation: (tx, ty)
        :param angle: rotation angle in radians
        """
        self.angle = angle_rad
        self.translation9 = translation9 # 2.9m箱的平移
        self.translation6 = (translation9[0], translation9[1] - 0.3)  # 2.6m箱的平移
        self.translation0 = (translation9[0], translation9[1] - 2)  # 空吊具的平移
        self.need_mirror = need_mirror

        self.roi_range = roi_range  # ROI范围

        self.roi_range = [0, -2, 3, 3]
        self.range1 = [0, 0.05, 2, 3]
        self.range2 = [0, -0.3, 0.15, 0.05]
        self.range3 = [0.15, -0.3, 2, 0.05]
        self.range4 = [0, -3, 0.19, -0.3]

    def _transform_pts(self, points, height_type = 2):
        '''
        _transform_pts 的 Docstring

        :param self: 说明
        :param points: 说明
        :param height_type: 0表示空吊具，1表示2.6m箱，2表示2.9m箱
        '''
        # 去掉吊具点云
        points = self._get_pts_in_range(points, [-0.3, -0.3, 0.3, 0.3])[1]  # 去掉支架上的点
        # points = self._get_pts_in_range(points, [-0.5, -0.5, 0.5, 0.5])[1]


        if self.need_mirror:
            points = points.copy()
            points[:,1] = -points[:,1]
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must be of shape (N, 2)")
        if height_type == 0:
            tx, ty = self.translation0
        elif height_type == 1:
            tx, ty = self.translation6
        else:
            tx, ty = self.translation9
        # Rotation matrix R
        c, s = np.cos(self.angle), np.sin(self.angle)
        R = np.array([[c, -s],
                      [s,  c]])
        # R * x + t
        pts =  points @ R.T + np.array([tx, ty])
        # pts = self._get_pts_in_range(pts, self.roi_range)[0]  # 只保留ROI内的点

        return pts

    def _get_pts_in_range(self, pts, range):
        """
        获取在指定范围内的点
        """
        mask = (pts[:, 0] >= range[0]) & (pts[:, 0] <= range[2]) & \
                (pts[:, 1] >= range[1]) & (pts[:, 1] <= range[3])
        return pts[mask], pts[~mask]

    def _get_pts_in_ranges(self, pts, ranges):
        """
        获取在多个指定范围内的点
        """
        combined_mask = np.zeros(pts.shape[0], dtype=bool)
        for range in ranges:
            mask = (pts[:, 0] >= range[0]) & (pts[:, 0] <= range[2]) & \
                   (pts[:, 1] >= range[1]) & (pts[:, 1] <= range[3])
            combined_mask |= mask
        return pts[combined_mask], pts[~combined_mask]

    def _get_pts_range(self, pts):
        '''
        得到一个列表，表示pts处于range1-4的哪几个
        '''
        in_ranges = []
        ranges = [self.range1, self.range2, self.range3, self.range4]
        for i, r in enumerate(ranges):
            mask = (pts[:, 0] >= r[0]) & (pts[:, 0] <= r[2]) & \
                   (pts[:, 1] >= r[1]) & (pts[:, 1] <= r[3])
            if np.any(mask):
                in_ranges.append(i+1)
        return in_ranges

    def _find_connected_components_dbscan(self, pts, mask, thr, min_samples=1):
        """
        用 DBSCAN 替代暴力法提取连通域
        pts: N×2 numpy array
        mask: boolean array of length N
        thr: 距离阈值 (eps)
        min_samples: 最小核心点数
        return: list of connected components，每个是 submask 下的索引列表
        """
        sub_pts = pts[mask]
        if sub_pts.shape[0] == 0:
            return []
        # DBSCAN 聚类
        db = DBSCAN(eps=thr, min_samples=min_samples, metric='euclidean').fit(sub_pts)
        labels = db.labels_
        components = []
        for label in set(labels):
            if label == -1:
                continue  # -1 是噪声点
            comp = np.where(labels == label)[0].tolist()
            components.append(comp)
        return components

    def _is_horizontal_line(self, points: np.ndarray, eps: float = 0.01) -> bool:
        """
        判断一组 2D 点是否近似构成水平线
        
        :param points: numpy array, shape (N, 2)
        :param eps: 垂直距离阈值
        :return: True / False
        """
        n = points.shape[0]
        if n < 2:
            return True  # 单个点或没有点视为水平
        
        # 计算y坐标的最小值和最大值
        y_min = np.min(points[:, 1])
        y_max = np.max(points[:, 1])
        
        # 计算y坐标的极差
        y_range = y_max - y_min
        
        # 判断y坐标的变化是否在阈值范围内
        return y_range < eps

    def _is_direction_consistent(self, points: np.ndarray, eps: float = 0.01) -> bool:
        """
        判断一组 2D 点是否方向一致（近似共线）

        :param points: numpy array, shape (N, 2)
        :param eps: 距离阈值
        :return: True / False
        """
        n = points.shape[0]
        if n < 3:
            return True  # 两点必然共线

        p0 = points[0]
        pN = points[-1]
        d = pN - p0

        norm = np.linalg.norm(d)
        if norm < eps:
            return False  # 首尾重合，方向不确定

        # 所有点相对 p0 的向量
        v = points - p0

        # 2D 叉积的模长（批量）
        cross = np.abs(v[:, 0] * d[1] - v[:, 1] * d[0])

        # 点到直线的垂直距离 = |cross| / |d|
        max_dist = np.max(cross) / norm

        return max_dist < eps

    def detect(self, device_id, points, height_type = 2, hoist_height = None, trolley_pos = None) -> LaserDetectResult:
        '''
        return: [0,0,0,0]，代表[侧面减速，侧面停止，向下减速，向下停止]，0无1有,2向下减速轻微
        '''
        res = [0,0,0,0]  # 默认无风险
        # height_type = 2
        # 1. 坐标变换和切割
        transformed_pts = self._transform_pts(points, height_type=height_type)
        risk_pts = self._get_pts_in_range(transformed_pts, self.roi_range)[0]

        # 3. 提取连通域
        components = self._find_connected_components_dbscan(risk_pts, np.ones(risk_pts.shape[0], dtype=bool), thr=0.02, min_samples=3)

        # 临时，单独为滑触线防撞设置的特殊逻辑
        if ((trolley_pos is not None) and (trolley_pos > 16) and # 首先要在第六栋
            (device_id == 44 or device_id == 45) and # 然后是对应的两个雷达
            hoist_height is not None and hoist_height < 5.0 # 最后是高度要低于5米
            ):

            # 向下减速逻辑直接根据高度判断
            if (hoist_height < 3.5):
                res[2] = 1  # 向下减速
            else:
                res[2] = 2  # 向下减速，轻微

            res[0] = 1  # 侧面一定需要减速

            for comp in components:
                comp_pts = risk_pts[comp]

                risk_pts_in_range1, _ = self._get_pts_in_range(comp_pts, self.range1)
                if risk_pts_in_range1.shape[0] > 0:
                    # 取出x轴最小值
                    min_x = np.min(risk_pts_in_range1[:,0])
                    if min_x <= 0.06:
                        res[1] = 1  # 侧面停止

            return LaserDetectResult(
                device_id=device_id,
                points=points,
                transformed_pts=transformed_pts,
                height_type=height_type,
                hoist_height=hoist_height if hoist_height is not None else 0,
                side_limit_signal=res[0],
                side_stop_signal=res[1], 
                lower_limit_signal=res[2],
                lower_stop_signal=res[3]
            )




        for comp in components:
            comp_pts = risk_pts[comp]

            # 判断每个连通域处于的防撞范围
            rangelist = self._get_pts_range(comp_pts)

            # 取出范围内的点
            ranges = []
            for r in rangelist:
                if r == 1:
                    ranges.append(self.range1)
                elif r == 2:
                    ranges.append(self.range2)
                elif r == 3:
                    ranges.append(self.range3)
                elif r == 4:
                    ranges.append(self.range4)
            comp_pts, _ = self._get_pts_in_ranges(comp_pts, ranges)
            print(f"设备{device_id} 连通域点数: {comp_pts.shape[0]}, 检测区: {rangelist}")

            # 区分所有的排列组合
            if set(rangelist) == {1}:

                # 判断是否是雨水飞溅的干扰
                if len(comp) < 6:
                    continue

                # 判断是否是本体
                if(
                    height_type !=0 and
                    np.max(comp_pts[:,0]) < 0.08 and
                    self._is_direction_consistent(comp_pts, eps=0.01)
                ):
                    # print("检测到本体，跳过该连通域")
                    continue
                # print(comp_pts)
                # 取出x轴最小值
                min_x = np.min(comp_pts[:,0])
                    
                print(f"设备{device_id} 侧面最小x: {min_x}")
                if (height_type == 0) and (np.max(comp_pts[:,0]) < 0.15) and (np.max(comp_pts[:,1]) < 1): # 抓箱时箱角露出的特殊处理
                    res[2] = 1  # 向下减速
                elif trolley_pos is not None and trolley_pos > 16 and min_x > 0.12:
                    # 滑触线位置特殊处理
                    res[0] = 1  # 侧面减速
                # 消除箱体自身点云在1区域的干扰，只有当它们构成水平线且x轴范围较小的时候才认为是侧面减速的信号
                elif (
                    height_type !=0 and
                    self._is_horizontal_line(comp_pts, eps=0.05) and
                    np.min(comp_pts[:,0]) < 0.005 
                ):
                    res[0] = 1  # 侧面减速
                elif 0.15< min_x <= 0.19:
                    res[1] = 1  # 侧面停止
                elif min_x <=0.15:
                    res[3]= 1  # 向下停止
                else:
                    res[0] = 1  # 侧面减速
            elif set(rangelist) == {2}: 
                res[2] = 1  # 向下减速
            elif set(rangelist) == {3}:
                res[0] = 1  # 侧面减速
            elif set(rangelist) == {4}:
                max_y = np.max(comp_pts[:,1])
                if max_y > -1.2:
                    res[2] = 1
                else:
                    res[2] = 2  # 向下减速，轻微
            elif set(rangelist) == {1,2}:
                if (height_type == 0) and (np.max(comp_pts[:,0]) < 0.15) and (np.max(comp_pts[:,1]) < 1): # 空抓箱特殊处理
                    res[2] = 1  # 向下减速
                # 消除箱体自身点云在1区域与2区域临界位置的干扰，只有当它们构成水平线且x轴范围较小的时候才认为是向下减速的信号，否则认为是侧面停止+向下停止
                elif (
                    height_type !=0 and
                    self._is_horizontal_line(comp_pts, eps=0.05) and
                    np.min(comp_pts[:,0]) < 0.005 
                ):
                    res[2] = 1 # 向下减速
                else:
                    res[1] = 1  # 侧面停止
                    res[3] = 1  # 向下停止
            elif set(rangelist) == {1,3}:
                # 取出x轴最小值
                min_x = np.min(comp_pts[:,0])
                if trolley_pos is not None and trolley_pos > 16 and (device_id == 44 or device_id == 45):
                    # 滑触线位置特殊处理
                    if min_x > 0.08:
                         res[0] = 1  # 侧面减速
                    elif min_x <= 0.08:
                         res[1] = 1  # 侧面停止
                elif min_x <= 0.2:
                    res[1] = 1  # 侧面停止
                else:
                    res[0] = 1  # 侧面减速
            elif set(rangelist) == {1,4}:
                # print("理论上不会出现的情况")
                pass
            elif set(rangelist) == {2,3}:
                print(np.min(comp_pts[:,0]))
                print("是否是直线:",self._is_horizontal_line(comp_pts, eps=0.05))
                print("直线长度:",np.max(comp_pts[:,0]) - np.min(comp_pts[:,0]))
                # 开底情况需要特殊处理
                if(height_type != 0 and hoist_height is not None and hoist_height < 3.5):
                    res[2] = 1  # 向下减速
                elif (
                    height_type !=0 and
                    self._is_horizontal_line(comp_pts, eps=0.05) and
                    np.min(comp_pts[:,0]) < 0.01 and
                    np.max(comp_pts[:,0]) - np.min(comp_pts[:,0]) > 0.15 and
                    np.max(comp_pts[:,0]) - np.min(comp_pts[:,0]) < 0.35
                ):
                    res[2] = 1 # 向下减速              
                else:
                    res[1] = 1  # 侧面停止
                    res[3] = 1  # 向下停止
            elif set(rangelist) == {2,4}:
                res[2] = 1  # 向下减速
            elif set(rangelist) == {3,4}:
                # 开底情况需要特殊处理
                if(height_type != 0 and hoist_height is not None and hoist_height < 3.5):
                    res[2] = 1  # 向下减速
                else:
                    res[1] = 1  # 侧面停止
                    res[3] = 1  # 向下停止
            elif set(rangelist) == {1,2,3}:
                # print("理论上不会出现的情况")
                pass
            elif set(rangelist) == {1,2,4}:
                res[1] = 1  # 侧面停止
                res[3] = 1  # 向下停止
            elif set(rangelist) == {1,3,4}:
                print("理论上不会出现的情况")
                pass
            elif set(rangelist) == {2,3,4}:
                # 开底情况需要特殊处理
                if(height_type != 0 and hoist_height is not None and hoist_height < 3.5):
                    res[2] = 1  # 向下减速
                else:
                    res[1] = 1  # 侧面停止
                    res[3] = 1  # 向下停止
            else:
                # print("理论上不会出现的情况")
                pass

            try:
                # if(device_id ==40):
                #     print(f"x: {np.min(comp_pts[:,0])}, y: {np.max(comp_pts[:,1])}, 箱高: {height_type}, 检测区: {rangelist}")
                #如果触发了任何停止，log这次的x,y，箱高,检测区等
                if res[1] == 1 or res[3] == 1:
                    print(f"设备{device_id} 触发停止，x: {np.min(comp_pts[:,0])}, y: {np.max(comp_pts[:,1])}, 箱高: {height_type}, 检测区: {rangelist}")
                if res[2] != 0:
                    print(f"设备{device_id} 触发向下减速，x: {np.min(comp_pts[:,0])}, y: {np.max(comp_pts[:,1])}, 箱高: {height_type}, 检测区: {rangelist},当前高度:{hoist_height},")
            except Exception as e:
                pass

        return LaserDetectResult(
            device_id=device_id,
            points=points,
            transformed_pts=transformed_pts,
            height_type=height_type,
            hoist_height=hoist_height if hoist_height is not None else 0,
            side_limit_signal=res[0],
            side_stop_signal=res[1], 
            lower_limit_signal=res[2],
            lower_stop_signal=res[3]
        )