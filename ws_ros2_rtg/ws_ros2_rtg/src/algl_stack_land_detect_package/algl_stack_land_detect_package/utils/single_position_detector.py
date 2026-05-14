import numpy as np

from algl_stack_land_detect_package.data_base import LaserDetectResult

from algorithms_package.configs.algl_config_base import StackLandLaserRoiConfig

from algl_stack_land_detect_package.utils.container_detector import ContainerDetector


class SinglePositionDetector(ContainerDetector):
    '''
    每一个单点激光单独配置
    '''
    def __init__(self,
                    type = 0,
                    roi_group: dict[float, StackLandLaserRoiConfig]={},
                    max_dist = 0.005,
                    min_x_span = 0.5,
                    container_height_roi_x=(0, 3),
                    container_height_roi_y=(-0.5, 0.5),
                    container_height_threshold=3.2,
                    occlusion_radius=0.12, 
                    occlusion_angle_sectors=36,
                    occlusion_threshold=0.5,
                    need_mirror=False,
                    need_treatment = False):
        '''
        type：0代表小车方向，1代表大车方向

        '''
        super().__init__(
            min_x_span=min_x_span,
            container_height_roi_x=container_height_roi_x, 
            container_height_roi_y=container_height_roi_y,
            container_height_threshold=container_height_threshold,
            occlusion_radius = occlusion_radius,
            occlusion_angle_sectors = occlusion_angle_sectors,
            occlusion_threshold = occlusion_threshold
        )

        self.type = type
        self.roi_group: dict[float, StackLandLaserRoiConfig] = roi_group
        self.max_dist = max_dist
        self.need_mirror = need_mirror
        self.need_treatment = need_treatment

    def _transform_pts(self, points):
        '''
        _transform_pts 的 Docstring
        
        :param self: 说明
        :param points: 说明
        '''

        if self.need_mirror:
            points = points.copy()
            points[:,1] = -points[:,1]

        return points

    def _filter_points(self, pts, roi: StackLandLaserRoiConfig):
        """
        对单帧激光数据进行过滤：
        去除 |x| > x_limit 或 |y| > y_limit 的点。
        返回过滤后的新点云。
        """
        mask = (
            (pts[:, 0] > roi.ROI_X[0]) & 
            (pts[:, 0] <= roi.ROI_X[1]) & 
            (pts[:, 1] > roi.ROI_Y[0]) & 
            (pts[:, 1] <= roi.ROI_Y[1]))
        filtered_pts = pts[mask]
        return filtered_pts

    def _cluster_by_dimension(self, points: np.ndarray, dim: int, max_dist: float):
        """
        根据指定维度聚类点
        :param points: n*d numpy数组
        :param dim: 选择聚类的维度
        :param max_dist: 同一簇内最大允许距离
        :return: list of clusters，每个簇是 numpy 数组，shape = (簇内点数, d)
        """
        if points is None or len(points) == 0:
            return []

        if dim < 0 or dim >= points.shape[1]:
            raise ValueError("dim out of range")

        # 按指定维度排序，保留原始索引
        sorted_idx = np.argsort(points[:, dim])
        sorted_points = points[sorted_idx]

        clusters = []
        cluster_idx = [0]

        for i in range(1, len(sorted_points)):
            if abs(sorted_points[i, dim] - sorted_points[i-1, dim]) <= max_dist:
                cluster_idx.append(i)
            else:
                clusters.append(sorted_points[cluster_idx])
                cluster_idx = [i]

        if cluster_idx:
            clusters.append(sorted_points[cluster_idx])

        return clusters

    def detect(self, pts, object_height) -> LaserDetectResult:
        '''
        检测并返回结果
        '''
        # 第一步：遮挡检测
        is_occluded, reason = self._check_occlusion(pts)
        
        if is_occluded:
            return LaserDetectResult(
                state=2,
                distance=-1.0,
                type=self.type,
                points=pts,
                filtered_points=np.empty((0, 3)),
                roi_x=(),
                roi_y=(),
            )

        pts = self._transform_pts(pts)
        
        # 根据集装箱高度选择ROI
        if object_height not in self.roi_group:
            return LaserDetectResult(
                state=-1,
                distance=-1.0,
                type=self.type,
                points=pts,
                filtered_points=np.empty((0, 3)),
                roi_x=(),
                roi_y=(),
            )
        
        roi = self.roi_group[object_height]

        filtered_pts = self._filter_points(pts, roi)
        if len(filtered_pts) == 0:     
            return LaserDetectResult(
                state=1,
                distance=0.0,
                type=self.type,
                points=pts,
                filtered_points=filtered_pts,
                roi_x=roi.ROI_X,
                roi_y=roi.ROI_Y
            )
        
        # 对大车L6方向的特殊处理
        if self.need_treatment:
            clusters = self._cluster_by_dimension(filtered_pts, 0, 0.005)

            # 处理台阶不明显时的斜坡数据
            clusters = [
                cluster for cluster in clusters 
                if cluster is not None and len(cluster) > 15
            ]
            
            # 筛选出y轴长度大于0.01m的聚类
            valid_clusters = [
                cluster for cluster in clusters 
                if cluster is not None and len(cluster) >= 2 and 
                (max(p[1] for p in cluster) - min(p[1] for p in cluster)) > 0.01
            ]

            # 选择距离X轴0点最近的聚类
            if valid_clusters:
                # 使用lambda计算距离，选择距离最小的聚类
                selected_cluster = min(
                    valid_clusters,
                    key=lambda c: abs(sum(p[0] for p in c) / len(c))
                )
                y_max = max(p[1] for p in selected_cluster)
                roi_y = (y_max, roi.ROI_Y[1])
                filtered_pts = self._filter_points(pts, StackLandLaserRoiConfig(
                    ROI_X=roi.ROI_X,
                    ROI_Y=roi_y
                ))
                clusters = self._cluster_by_dimension(filtered_pts, 0, self.max_dist)
        else:
            clusters = self._cluster_by_dimension(filtered_pts, 0, self.max_dist)
      
        if len(clusters) == 0:
            return LaserDetectResult(
                state=1,
                distance=0.0,
                type=self.type,
                points=pts,
                filtered_points=np.empty((0, 3)),
                roi_x=roi.ROI_X,
                roi_y=roi.ROI_Y
            )
        
        # 按簇大小排序（降序）
        clusters_sorted = sorted(clusters, key=len, reverse=True)

        if len(clusters_sorted) >= 3 and self.type == 1:
            print(f"检测到 {len(clusters_sorted)} 个簇，最大簇大小：{len(clusters_sorted[0])} 点，第二大簇大小：{len(clusters_sorted[1])} 点，第三大簇大小：{len(clusters_sorted[2])} 点")     
            final_cluster = clusters_sorted[0]
            center0 = clusters_sorted[0][:, 0].mean()  # 第0簇 x 坐标平均
            center1 = clusters_sorted[1][:, 0].mean()  # 第1簇 x 坐标平均
            center2 = clusters_sorted[2][:, 0].mean()  # 第2簇 x 坐标平均

            # 大车方向考虑锁孔
            if abs(center0 - center1) < 0.3:
                final_cluster = np.vstack([final_cluster, clusters_sorted[1]])
                if abs(center0 - center2) < 0.3:
                    final_cluster = np.vstack([final_cluster, clusters_sorted[2]])
        else:
            final_cluster = clusters_sorted[0]
        
        distance = (max(final_cluster, key=lambda x: x[1])[1] - min(final_cluster, key=lambda x: x[1])[1])

        return LaserDetectResult(
            state=1,
            distance=distance,
            type=self.type,
            points=pts,
            filtered_points=filtered_pts,
            roi_x=roi.ROI_X,
            roi_y=roi.ROI_Y
        )