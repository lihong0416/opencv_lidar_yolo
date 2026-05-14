from itertools import count
import open3d as o3d
import numpy as np

import time





bound_dict_653 = {
    1: [[-100, -100, -100],[100, -1, 100]],
    2: [[-100, 0.5, -100],[100, 100, 100]],
    3: [[-100, -9, -100],[100, 5, -0]],
    4: [[-100, -4.9, 0],[100, 8.7, 100]]
}

max_height = 18.0

height_threshold_dict_653 = {
    1: 25.6 - max_height,
    2: 22.6 - max_height,
    3: 22.5 - max_height,
    4: 24.4 - max_height
}



class SevenContainerDetector:


    def __init__(self,
                 save_path,
                 bound_dict = bound_dict_653, 
                 height_threshold_dict = height_threshold_dict_653):
        self.bound_dict = bound_dict
        self.height_threshold_dict = height_threshold_dict
        self.save_path = save_path
        self.count = 0.
        self.counts = [0., 0., 0., 0.]

    def _crop_spreader(self,points, id):

        min_bound = self.bound_dict[id][0]
        max_bound = self.bound_dict[id][1]

        # 计算每个点是否在包围框内
        in_mask = np.all((points >= min_bound) & (points <= max_bound), axis=1)
        # 提取框外的点

        points_out = points[~in_mask]
        
        # 创建新的点云对象
        
        return points_out


    def _get_heigher_points(self, points, id):
        x_threshold = self.height_threshold_dict[id]       
        mask = (
            (points[:, 0] < x_threshold) 
            & (points[:, 0] > (x_threshold - 1) )
            & (points[:,0] > 0)
            )
        points_filtered = points[mask]

        return points_filtered
    
    
    def _crop_gantry(self, points, id, trolley_pos):
        # TODO 写成配置的形式
        gantry_bound_dict_653 = {
            1: [[-100, 15. - trolley_pos, -100],[100, 100, 100]],
            2: [[-100, -100, -100],[100, 3.06 - trolley_pos, 100]],
            3: [[-100, -100, trolley_pos - 4.5],[100, 100, 100]],
            4: [[-100, -100, -100],[100, 100, trolley_pos - 15.5]]
        }

        min_bound, max_bound = gantry_bound_dict_653[id]

        # 计算每个点是否在包围框内
        in_mask = np.all((points >= min_bound) & (points <= max_bound), axis=1)
        
        # 提取框外的点
        points_out = points[~in_mask]

        return points_out


    def detect(self, pcd, id, trolley_pos):
        # 去噪
        clean_pcd, ind = pcd.remove_radius_outlier(
            nb_points=10,     # 半径内最少点数
            radius=0.5       # 搜索半径（单位与点云一致）
        )

        # o3d.io.write_point_cloud('./' +f'{id}' + ".pcd", pcd)

        # 去除吊具
        points_out = self._crop_spreader(np.array(clean_pcd.points), id)
        # 去除大车
        points_out = self._crop_gantry(points_out,id, trolley_pos)

        # 获取超过高度的点云
        points_heigher= self._get_heigher_points(points_out, id)

        # 判断
        if points_heigher.shape[0] > 10:
            # print(points_heigher)
            o3d.io.write_point_cloud(self.save_path + '/' +f'{id}/' +str(time.time()) + ".pcd", pcd)
            self.counts[id - 1] += 1
            if self.counts[id - 1] >5:
                self.counts[id - 1] = 5
               
        else:
            self.counts[id - 1] -= 0.1 
            # TODO 限制数值范围
            if self.counts[id - 1] < 0:
                self.counts[id - 1] = 0
            
        if max(self.counts) >= 3:
            return True
        
        return False










