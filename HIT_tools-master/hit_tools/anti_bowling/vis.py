import numpy as np
from sklearn.cluster import DBSCAN


class visulaizer:

    def __init__(self,
                 translation9,
                 angle_rad,
                 need_Mirror = False):
        '''
        __init__ 的 Docstring
        
        :param self: 
        :param translation: (tx, ty)
        :param angle: rotation angle in radians
        '''
        self.translation9 = translation9 # 2.9m箱的平移
        self.translation6 = (translation9[0], translation9[1] - 0.3)  # 2.6m箱的平移
        self.translation0 = (translation9[0], translation9[1] - 2)  # 空吊具的平移
        print("translation9:", self.translation9)
        self.angle = angle_rad
        self.need_Mirror = need_Mirror

        # 总的范围（min_x, min_y, max_x, max_y），下面同理
        self.roi_range = [-0.1, -2, 3, 3]
        self.range1 = [0, 0.05, 2, 3]
        self.range2 = [0, -0.3, 0.15, 0.05]
        self.range3 = [0.15, -0.3, 2, 0.05]
        self.range4 = [0, -3, 0.1, -0.3]

    def _get_pts_in_range(self, pts, range):
        """
        获取在指定范围内的点
        """
        mask = (pts[:, 0] >= range[0]) & (pts[:, 0] <= range[2]) & \
               (pts[:, 1] >= range[1]) & (pts[:, 1] <= range[3])
        return pts[mask], pts[~mask]
    
    def _transform_pts(self, points, height_type = 2):
        '''
        _transform_pts 的 Docstring
        
        :param self: 说明
        :param points: 说明
        :param height_type: 0表示空吊具，1表示2.6m箱，2表示2.9m箱
        '''
        # 去掉吊具点云
        points = self._get_pts_in_range(points, [-0.3, -0.3, 0.3, 0.3])[1]  # 去掉支架上的点
        

        if self.need_Mirror:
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

    def _find_connected_components_dbscan(self, pts, mask, thr=0.02, min_samples=1):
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
    
    # def _visualize_components(self, full_points, components, save_path=None):
    #     """
    #     可视化连通域分割结果。
    #     full_points: 全部点云 (N,2)
    #     components: 连通域索引列表（每个元素是子集下的索引，需映射到 full_points）
    #     save_path: 可选，保存路径
    #     """
    #     import matplotlib.pyplot as plt
    #     import itertools
    #     plt.figure(figsize=(6, 6))
    #     # 背景点
    #     plt.scatter(full_points[:, 0], full_points[:, 1], c='lightgray', s=1, label='All points')
    #     # 颜色循环
    #     color_list = [
    #         'red', 'blue', 'orange', 'purple', 'green',
    #         'cyan', 'magenta', 'brown', 'olive', 'pink',
    #         'gray', 'gold', 'navy'
    #     ]
    #     color_cycle = itertools.cycle(color_list)
    #     # 画上四个区域
    #     ranges = [self.range1, self.range2, self.range3, self.range4]
    #     for i, box in enumerate(ranges):
    #         min_x, min_y, max_x, max_y = box
    #         rect = plt.Rectangle(
    #             (min_x, min_y),
    #             max_x - min_x,
    #             max_y - min_y,
    #             linewidth=1,
    #             edgecolor='black',
    #             facecolor='none',
    #             linestyle='--'
    #         )
    #         plt.gca().add_patch(rect)


    #     # 画每个连通域
    #     for idx, comp in enumerate(components):
    #         if len(comp) == 0:
    #             continue
    #         # comp 是 full_points 的子集索引
    #         pts = full_points[comp]
    #         plt.scatter(pts[:, 0], pts[:, 1], s=8, color=next(color_cycle), label=f'Component {idx+1}')
    #     plt.axis('equal')
    #     plt.xlabel('X (m)')
    #     plt.ylabel('Y (m)')
    #     plt.title('Connected Components Visualization')
    #     plt.legend(markerscale=2, fontsize=8)
    #     if save_path:
    #         plt.savefig(save_path, dpi=300, bbox_inches='tight')
    #         plt.close()
    #         print(f"✅ 已保存连通域图像: {save_path}")
    #     else:
    #         plt.show()

    def _visualize_components(self, full_points, components, save_path=None):
        """
        可视化连通域分割结果。
        full_points: 全部点云 (N,2)
        components: 连通域索引列表（每个元素是子集下的索引，需映射到 full_points）
        save_path: 可选，保存路径
        """
        import matplotlib.pyplot as plt
        import itertools
        plt.figure(figsize=(6, 6))
        
        # 1. 绘制背景点
        plt.scatter(full_points[:, 0], full_points[:, 1], c='lightgray', s=1, label='All points')
        
        # 2. 绘制四个区域
        ranges = [self.range1, self.range2, self.range3, self.range4]
        for i, box in enumerate(ranges):
            min_x, min_y, max_x, max_y = box
            rect = plt.Rectangle(
                (min_x, min_y),
                max_x - min_x,
                max_y - min_y,
                linewidth=1,
                edgecolor='black',
                facecolor='none',
                linestyle='--'
            )
            plt.gca().add_patch(rect)
        
        # 3. 绘制以(0,0)为原点的坐标系
        ax = plt.gca()
        
        # 设置坐标轴原点在(0,0)
        ax.spines['left'].set_position('zero')
        ax.spines['bottom'].set_position('zero')
        
        # 隐藏右边和上边的轴线
        ax.spines['right'].set_color('none')
        ax.spines['top'].set_color('none')
        
        # 设置箭头
        ax.plot(1, 0, ">k", transform=ax.get_yaxis_transform(), clip_on=False)
        ax.plot(0, 1, "^k", transform=ax.get_xaxis_transform(), clip_on=False)
        
        # 添加坐标轴标签
        plt.text(0.5, -0.1, 'X (m)', transform=ax.transAxes, ha='center', va='top')
        plt.text(-0.1, 0.5, 'Y (m)', transform=ax.transAxes, ha='right', va='center', rotation=90)
        
        # 4. 标记原点(0,0)
        # plt.scatter([0], [0], color='red', s=50, marker='o', label='Origin (0,0)')
        # plt.text(0.1, 0.1, '(0,0)', fontsize=10, color='red')
        
        # 5. 绘制网格
        plt.grid(True, linestyle='--', alpha=0.5)
        
        # 6. 绘制每个连通域
        color_list = [
            'red', 'blue', 'orange', 'purple', 'green',
            'cyan', 'magenta', 'brown', 'olive', 'pink',
            'gray', 'gold', 'navy'
        ]
        color_cycle = itertools.cycle(color_list)
        
        for idx, comp in enumerate(components):
            if len(comp) == 0:
                continue
            # comp 是 full_points 的子集索引
            pts = full_points[comp]
            plt.scatter(pts[:, 0], pts[:, 1], s=2, color=next(color_cycle), label=f'Component {idx+1}')
        
        # 设置坐标轴范围
        plt.xlim(self.roi_range[0], self.roi_range[2])
        plt.ylim(self.roi_range[1], self.roi_range[3])
        
        plt.axis('equal')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title('Connected Components Visualization with Coordinate System')
        plt.legend(markerscale=2, fontsize=8, loc='upper right')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ 已保存连通域图像: {save_path}")
        else:
            plt.show()

    def visulize(self, points, height_type, img_save_path):
        # 1. 坐标变换和切割
        transformed_pts = self._transform_pts(points, height_type=height_type)
        risk_pts = self._get_pts_in_range(transformed_pts, self.roi_range)[0]
        
        # 3. 提取连通域
        components = self._find_connected_components_dbscan(risk_pts, np.ones(risk_pts.shape[0], dtype=bool), thr=0.05, min_samples=3)

        self._visualize_components(risk_pts, components, img_save_path)


config_dicts = {
    653: {
        40: ((-0.05, 3.25), -90 * np.pi / 180, False),
        41: ((0.05, 3.48), -88.5 * np.pi / 180, True),
        42: ((0.05, 3.48), -89.5 * np.pi / 180, False),
        43: ((0.0, 3.25), -90 * np.pi / 180, False),
        44: ((0.03, 3.45), -89.5 * np.pi / 180, True),
        45: ((0.03, 3.45), -90.9 * np.pi / 180, False),
    },
    654_0: {
        40: ((0.0, 2.95 + 0.3), -91.2 * np.pi / 180, False),
        41: ((0.05, 3.24 + 0.3), -90.3 * np.pi / 180, True),
        42: ((0.05, 3.24 + 0.3), -91.2 * np.pi / 180, False),
        43: ((0.0, 2.95 + 0.3), -90 * np.pi / 180, False),
        44: ((0.02, 3.22 + 0.3), -90 * np.pi / 180, True),
        45: ((0.02, 3.2 + 0.3), -90.6 * np.pi / 180, False),
    },
    # 652 40尺高箱
    652: {
        40: ((-0.05, 2.96 + 0.3), -91 * np.pi / 180, False),
        41: ((0.05, 3.18 + 0.3), -87 * np.pi / 180, True),
        42: ((0.05, 3.27 + 0.3), -89. * np.pi / 180, False),
        43: ((0.0, 2.96 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.01, 3.27 + 0.3), -89 * np.pi / 180, True),
        45: ((0.06, 3.27 + 0.3), -88.5 * np.pi / 180, False),
    },
    # 652 40尺矮箱
    652_2: {
        40: ((-0.05, 2.95 + 0.3), -92 * np.pi / 180, False),
        41: ((0.05, 3.17 + 0.3), -87. * np.pi / 180, True),
        42: ((0.05, 3.22 + 0.3), -89. * np.pi / 180, False),
        43: ((0.0, 2.95 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.01, 3.21 + 0.3), -89 * np.pi / 180, True),
        45: ((0.01, 3.21 + 0.3), -89 * np.pi / 180, False),
    },
    # 652 20尺箱
    652_3: {
        40: ((-0.05, 2.94 + 0.3), -90.5 * np.pi / 180, False),
        41: ((0.05, 3.16 + 0.3), -87. * np.pi / 180, True),
        42: ((0.05, 3.21 + 0.3), -89. * np.pi / 180, False),
        43: ((-0.01, 2.94 + 0.3), -89 * np.pi / 180, False),
        44: ((0.03, 3.2 + 0.3), -89 * np.pi / 180, True),
        45: ((0.03, 3.17 + 0.3), -89.5 * np.pi / 180, False),
    },
    654_1: {
        40: ((0.05, 2.96 + 0.3), -91.7 * np.pi / 180, False),
        41: ((0.05, 3.22 + 0.3), -90 * np.pi / 180, True),
        42: ((0.05, 3.22 + 0.3), -91.5 * np.pi / 180, False),
        43: ((0.03, 2.95 + 0.3), -91.2 * np.pi / 180, False),
        44: ((0.02, 3.22 + 0.3), -90.5 * np.pi / 180, True),
        45: ((0.02, 3.22 + 0.3), -90.6 * np.pi / 180, False),
    },
    654_2: {
        40: ((0.05, 2.96 + 0.3), -91.7 * np.pi / 180, False),
        41: ((0.05, 3.22 + 0.3), -90 * np.pi / 180, True),
        42: ((0.05, 3.22 + 0.3), -91.8 * np.pi / 180, False),
        43: ((0.0, 2.94 + 0.3), -91 * np.pi / 180, False),
        44: ((0.03, 3.22 + 0.3), -90.5 * np.pi / 180, True),
        45: ((0.02, 3.22 + 0.3), -90.6 * np.pi / 180, False),
    },
    654: {
        40: ((0.05, 2.96 + 0.3), -91.7 * np.pi / 180, False),
        41: ((0.05, 3.22 + 0.3), -90 * np.pi / 180, True),
        42: ((0.05, 3.22 + 0.3), -91.5 * np.pi / 180, False),
        43: ((0.0, 2.94 + 0.3), -91.2 * np.pi / 180, False),
        44: ((0.03, 3.22 + 0.3), -90.5 * np.pi / 180, True),
        45: ((0.02, 3.22 + 0.3), -90.6 * np.pi / 180, False),
    },
    # 655 40尺高箱
    655_1: {
        40: ((0.03, 2.96 + 0.3), -91.5 * np.pi / 180, False),
        41: ((0.05, 3.2 + 0.3), -89.3 * np.pi / 180, True),
        42: ((0.04, 3.22 + 0.3), -89.5 * np.pi / 180, False),
        43: ((0.01, 2.96 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.03, 3.23 + 0.3), -88.8 * np.pi / 180, True),
        45: ((0.03, 3.23 + 0.3), -89 * np.pi / 180, False),
    },
    # 655 20尺箱
    655_2: {
        40: ((0.0, 2.96 + 0.3), -91 * np.pi / 180, False),
        41: ((0.03, 3.2 + 0.3), -89.3 * np.pi / 180, True),
        42: ((0.05, 3.2 + 0.3), -89 * np.pi / 180, False),
        43: ((0.0, 2.96 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.03, 3.18 + 0.3), -88.8 * np.pi / 180, True),
        45: ((0.03, 3.23 + 0.3), -88.8 * np.pi / 180, False),
    },
    # 655 40尺矮箱
    655_3: {
        40: ((0.0, 2.96 + 0.3), -91 * np.pi / 180, False),
        41: ((0.05, 3.2 + 0.3), -89. * np.pi / 180, True),
        42: ((0.05, 3.23 + 0.3), -89 * np.pi / 180, False),
        43: ((0.01, 2.96 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.03, 3.24 + 0.3), -89 * np.pi / 180, True),
        45: ((0.03, 3.23 + 0.3), -88.8 * np.pi / 180, False),
    },
    655: {
        40: ((0.0, 2.96 + 0.3), -91.5 * np.pi / 180, False),
        41: ((0.03, 3.2 + 0.3), -89.3 * np.pi / 180, True),
        42: ((0.04, 3.22 + 0.3), -89.5 * np.pi / 180, False),
        43: ((0.01, 2.96 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.03, 3.23 + 0.3), -88.8 * np.pi / 180, True),
        45: ((0.03, 3.23 + 0.3), -88.8 * np.pi / 180, False),
    }

}


if __name__ == "__main__":
    gantry_id = 655 # 653大车
    device_id = 44 # 传感器ID
    height_type = 2  # 0表示空吊具，1表示2.6m箱，2表示2.9m箱
    
    npy_path = r"E:\work\port\data\fangdabaolin\2-27\device_44\laser_44_20260227_0153_output\1772128394_0.npy"
    img_save_path = r"E:\work\port\data\fangdabaolin\2-27\device_44\laser_44_20260227_0153_output\1772128394_0_3"

    data = np.load(npy_path)

    # 取出二维点
    points_2d = data[:, :2]

    # 初始化 visulaizer
    config_dict = config_dicts[gantry_id]  # 假设是653大车
    translation, angle_rad, need_Mirror = config_dict[device_id]
    visualizer = visulaizer(translation, angle_rad, need_Mirror)
    visualizer.visulize(points_2d, height_type, img_save_path)


    





