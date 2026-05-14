from concurrent.futures import thread
from termios import CRPRNT
import numpy as np
import open3d as o3d
from sympy import false
from .BayPcdMapUtil import *
import bisect

from collections import deque

import threading
import math

# 初始位姿
T1 = np.array([
    [ 0., 0., -1., 0.],
    [ 0., 1., 0., 0.],
    [ 1., 0., 0., 0.29135],
    [ 0., 0., 0., 1.],
    
])
T2 = np.array([
    [ 0., 0., -1., 1.114925],
    [ 0., 1., 0., -6.630675 - 0.1],
    [ 1., 0., 0., 3.17675],
    [ 0., 0., 0., 1.],
    
])
T3 = np.array([
    [ 0., -1., 0., -1.803025],
    [ 0., 0., -1., -6.606425],
    [ 1., 0., 0., 3.40935],
    [ 0., 0., 0., 1.],
    
])
T4 = np.array([
    [ 0., -1., 0., 1.89865],
    [ 0., 0., -1., -0.718195],
    [ 1., 0., 0., 1.5278],
    [ 0., 0., 0., 1.],
            
])




class RegistrationTool():
    '''
    配准工具
    带有_前缀会直接运用配准结果
    '''
    def __init__(self):
        pass

    def point_to_point_icp(self, source, target, threshold = 0.1, trans_init = np.eye(4)):
    
        reg_p2p = o3d.pipelines.registration.registration_icp(
            source,
            target,
            threshold,
            trans_init,
            o3d.pipelines.registration.TransformationEstimationPointToPoint())
        return reg_p2p
    
    def pyramid_p2p(self, source, target, thresholds_list = [0.1]):
        '''
        金字塔p2p配准
        '''
        trans_init = np.eye(4)
        for threshold in thresholds_list:

            result = self.point_to_point_icp(source, target, threshold, trans_init)
            
            trans_init = result.transformation
            # draw(pcd.paint_uniform_color([0, 1, 1]), self.bay_pcd.paint_uniform_color([1, 0, 0]))
        return result



class BayPcdMap():
    '''
    用于纯点云的整个堆场重建
    需要plc_info提供初始姿态，并作为后置校验
    '''
    def __init__(self, max_length = 10):
        
        self.registrationTool = RegistrationTool()
        self.pcd_queue = deque(maxlen=max_length)
        self.position_deviation = 0 #根据配准结果不断的修正小车位置
        self.last_whole_pcd = None # 最近的一个，是由max_length张点云拼接成的点云
        self.max_length = max_length
        self.current_pcd = None
        
        self.lock = threading.Lock()

    def reset(self):
        self.position_deviation = 0
        self.last_whole_pcd = None # 最终的点云
        self.pcd_queue.clear()
        self.current_pcd = None        

    def input_pcds(self, pcd1, pcd2, pcd3, pcd4, trolley_position = 0.1):
        '''
        获取四个传感器的值，更新点云
        '''
        self.lock.acquire()
        # 单帧配准与初始变换

        pcd = self._multi_perspective_fusion(pcd1, pcd2, pcd3, pcd4, T1, T2, T3, T4)
        # o3d.io.write_point_cloud(f'/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/test_data/crop/{time.time()}.pcd', pcd)
        
        # 去掉吊具
        pcd = self._crop_out_spreader(pcd)

        # 去噪
        pcd, _ = pcd.remove_radius_outlier(nb_points = 16, radius = 0.3)

        pcd.translate((0, trolley_position + 4 - 0.8-0.2, 0))       

        # 如果是第一帧，初始化就可以
        if not self.pcd_queue:          # 如果是第一帧
            self.position_deviation = 0
            self.pcd_queue.append(pcd)
        else:                           #不是第一帧，就要配准
            result = self._register(pcd)
            # 判断配准效果
            max_correspondence_distance = 0.1  # 距离阈值
            res = o3d.pipelines.registration.evaluate_registration(
                pcd, self.current_pcd,
                max_correspondence_distance,
                result.transformation
            )
            # 配准成功，入队，并且修正小车位置偏移
            # print(result.transformation)
            if (res.fitness>0.5 and self._check_registration_result(result.transformation)):
                self.pcd_queue.append(pcd.transform(result.transformation))
                weight = 1/len(self.pcd_queue)
                self.position_deviation = weight * (- result.transformation[1][3]) + (1- weight) * self.position_deviation
            
            # 配准失败，一切重来
            else:
                print('重新建图')
                self.pcd_queue.clear()
                self.pcd_queue.append(pcd)
                self.position_deviation = 0

            # draw(pcd.paint_uniform_color([0, 1, 1]), self.bay_pcd.paint_uniform_color([1, 0, 0]))         

        # 更新重建结果
        merged = o3d.geometry.PointCloud()
        for pc in self.pcd_queue:
            merged += pc  # 合并所有点云
        
        # 降采样 
        downsampled = merged.voxel_down_sample(voxel_size=0.01)
        downsampled.translate((0,self.position_deviation,0))
        self.current_pcd = downsampled
        
        if len(self.pcd_queue) == self.max_length:
            self.last_whole_pcd = self.current_pcd
            print('更新最终点云')

        self.lock.release()      

    def _register(self, pcd):
        if not self.pcd_queue:
            return pcd
        # 金字塔p2p配准
        res = self.registrationTool.pyramid_p2p(pcd, self.current_pcd, thresholds_list = [1, 0.5, 0.1, 0.03])
        return res
    
    def _multi_perspective_fusion(self, pcd1_, pcd2_, pcd3_, pcd4_, T1, T2, T3, T4):
        '''
        多视角融合
        '''
        # 初始化位姿变换
        pcd1 = copy.deepcopy(pcd1_)
        pcd2 = copy.deepcopy(pcd2_)
        pcd3 = copy.deepcopy(pcd3_)
        pcd4 = copy.deepcopy(pcd4_)
        
        pcd1 = pcd1.transform(T1)
        pcd2 = pcd2.transform(T2)
        pcd3 = pcd3.transform(T3)
        pcd4 = pcd4.transform(T4)

        # 垂直校正
        pcd1 = correct_point_cloud_orientation(pcd1)
        pcd2 = correct_point_cloud_orientation(pcd2)
        pcd3 = correct_point_cloud_orientation(pcd3)
        pcd4 = correct_point_cloud_orientation(pcd4)

        # 进行icp配准
        # t2 = self.registrationTool.point_to_point_icp(pcd2, pcd1, 0.1).transformation
        # pcd2.transform(t2)
        # t3 = self.registrationTool.point_to_point_icp(pcd3, pcd1, 0.1).transformation
        # pcd3.transform(t3)
        # t4 = self.registrationTool.point_to_point_icp(pcd4, pcd1, 0.1).transformation
        # pcd4.transform(t4)

        res_pcd = pcd1+pcd2+pcd3+pcd4
        res_pcd = correct_point_cloud_orientation(res_pcd)
        return res_pcd
    

    def _crop_out_spreader(self, pcd):
        min_bound = [-6.7,-4.8, 0]
        max_bound = [6.7,-1.8,9]
        
        # Convert bounds to numpy arrays if they are lists
        min_bound = np.asarray(min_bound)
        max_bound = np.asarray(max_bound)
        
        # Create the bounding box
        box = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
        
        # Get indices of points inside the box
        inside_indices = box.get_point_indices_within_bounding_box(pcd.points)
        
        # Invert the selection to get points outside the box
        all_indices = np.arange(len(pcd.points))
        outside_indices = np.setdiff1d(all_indices, inside_indices)
        
        # Select the remaining points (outside the box)
        remaining_pcd = pcd.select_by_index(outside_indices)
        
        return remaining_pcd
    
    def _check_registration_result(
            self,
            transformation_matrix, 
            max_translation=(0.1, 0.1, 0.1), 
            max_rotation_deg=3.0):
        """
        检查配准结果的变换矩阵是否符合标准
        
        参数:
            transformation_matrix (np.ndarray): 4x4变换矩阵
            max_translation (tuple): 允许的最大平移量(x,y,z)
            max_rotation_deg (float): 允许的最大旋转角度(度)
            
        返回:
            dict: {
                'is_valid': bool,
                'translation_check': (bool, bool, bool),
                'rotation_check': bool,
                'actual_translation': (float, float, float),
                'actual_rotation_deg': float
            }
        """
        # 确保输入是numpy数组
        T = np.asarray(transformation_matrix)
        
        # 检查矩阵形状
        if T.shape != (4, 4):
            raise ValueError("变换矩阵必须是4x4的numpy数组")
        
        # 提取平移分量
        translation = T[:3, 3]
        tx, ty, tz = translation
        
        # 提取旋转矩阵
        rotation_matrix = T[:3, :3]
        
        # 计算旋转角度(使用轴角表示法)
        trace = np.trace(rotation_matrix)
        theta_rad = math.acos(min(max((trace - 1) / 2, -1.0), 1.0))  # 避免数值误差导致的超出[-1,1]范围
        theta_deg = math.degrees(theta_rad)
        
        # 检查平移
        tx_ok = abs(tx) <= max_translation[0]
        ty_ok = abs(ty) <= max_translation[1]
        tz_ok = abs(tz) <= max_translation[2]
        
        # 检查旋转
        rotation_ok = theta_deg <= max_rotation_deg
        
        # 综合结果
        is_valid = tx_ok and ty_ok and tz_ok and rotation_ok
        
        return is_valid

    def get_map(self):
        with self.lock:
            return self.last_whole_pcd, len(self.pcd_queue) == self.max_length
    
    def get_current_map(self):
        with self.lock:
            return self.current_pcd
        
# 一点工具函数
def find_closest_index(arr, target):
    closest_idx = 0
    min_diff = float('inf')
    
    for i, num in enumerate(arr):
        diff = abs(num - target)
        if diff < min_diff:
            min_diff = diff
            closest_idx = i

    return closest_idx



    
        
        
class ContainerDetecter():
    def __init__(self, row_number):
        '''
        row_number: 排数，包括车道
        '''
        self.row_number = row_number

        # 每一个排参考的[排号 大车位置 小车位置]，都是相对位置
        self.ROW_POSITION_REFERENCE = np.array([
            [0, 0.54],
            [0, 3.51],
            [0, 6.47],
            [0, 9.28],
            [0, 12.03],
            [0, 14.91],
            [0, 17.87]
        ])

        # [大车位置 小车位置 高度 是否扫描到了(0否1是)]
        self.res = np.array([[0., 0., 0., 0.] for _ in range(row_number)])

    def reset_res(self):
        self.res = np.array([[0., 0., 0., 0.] for _ in range(self.row_number)])


    def renew_res(self, pcd_):
        '''
        输入一帧点云，更新扫描结果
        '''
        print('更新检测结果')
        
        # 通过单帧计算结果给出扫描结果
        frame_res = self._get_frame_cal(pcd_)

        for center_gantry, center_trolley, height in frame_res:
            
            idx = find_closest_index(self.ROW_POSITION_REFERENCE[:, 1], center_trolley)
            self.res[idx] = [center_gantry, center_trolley, height, 1.]
        
        # 检查遮挡
        for i in range(self.row_number) :
            
            has_points, height = self.check_row(i, pcd_)
            if has_points:

                self.res[i] = [
                            self.ROW_POSITION_REFERENCE[i][0],
                            self.ROW_POSITION_REFERENCE[i][1],
                            height,
                            1]


    def get_res(self):
        return self.res     
        


    def _get_frame_cal(self, pcd_):
        '''
        基本弃用
        先对点云进行ROI裁剪和水平校准，然后找出符合要求的集装箱顶面，给出每个顶面的小车位置、大车位置、高度
        '''
        return []
        res = []
        pcd = copy.deepcopy(pcd_)
        
        # 获取ROI
        # pcd = crop_by_bound(pcd, min_bound = [-3, 0.2, 10], max_bound = [3, 15.6+6, 25])
        
        pcd = crop_by_bound(pcd, min_bound = [-3, -2, 8], max_bound = [3, 15.6+4.5, 25])
        
        # 检测平面
        pcds, model = detect_plane(pcd, num_thread=2000)
        # print('平面数量',len(pcds))
        for plane_pad in pcds:        
            points_np = np.asarray(plane_pad.points)
            # 聚类
            clusters = cluster_point_cloud(points=points_np, eps=0.1, min_samples=30, use_only_y=True)
            # print('聚类结果', len(clusters))
            
            for points in clusters:
                # 创建Open3D点云对象
                # xxx = o3d.geometry.PointCloud()
                # xxx.points = o3d.utility.Vector3dVector(points)
                
                
                # 通过点云数量再次筛选
                if(points.shape[0] < 2000):
                    continue

                pcd2d = points[:, :2]

                height = 25.9 - points[:, 2].mean()

                hull = cv2.convexHull(pcd2d.astype(np.float32))

                # 计算最小外接矩形
                rect = cv2.minAreaRect(hull)
                # rect[0]: 矩形中心点坐标 (x,y)
                # rect[1]: 矩形宽度和高度 (width, height)
                # rect[2]: 旋转角度（度，范围[-90,0]）
                
                # 计算中心点
                big_center_trolley = rect[0][1]  # 小车方向，大平面的中心点
                center_gantry = rect[0][0]  # 大车方向，大平面的中心点
                
                # 计算小平面小车方向的位置
                length, width = rect[1]
                if abs(rect[2]) > 80:
                    width, length = rect[1]
                print('info:', height, length, width, big_center_trolley, center_gantry)
                center_trolleys = calculate_segment_centers(width, big_center_trolley, tolerance=1)
                for center_trolley in center_trolleys:
                    center_trolley = center_trolley  # 将小车位置加上小车偏移量
                    
                    res.append((center_gantry, center_trolley, height))
                    

        return res
    

    def check_row(self, idx, pcd_):
        '''
        检查对应位置，是不是地面
        '''
        
        
        # 检查对应位置的点云
        # 计算 AABB 的 min_bound 和 max_bound
        pcd = copy.deepcopy(pcd_)
        position = self.ROW_POSITION_REFERENCE[idx][1]
        center = [0, position, 0]
        half_extent = np.array([3, 0.5, 100])
        min_bound = np.array(center) - half_extent
        min_bound[2] = 8.5 # 通过高度将吊具去掉
        max_bound = np.array(center) + half_extent

        cropped_pcd = crop_by_bound(pcd, min_bound, max_bound)

        z_mean = np.median(np.asarray(cropped_pcd.points)[:, 2]) if cropped_pcd.points else None

        
        # 对应位置点云数量小于00认为是没扫到
        if len(cropped_pcd.points) > 50:
            return True, max(25.9 - z_mean, 0.) # type: ignore
        
        return False, 0
        


    def heigh_container_det(self, pcd):
        '''
        最高点是不是高于17.6
        26 - 17.6 = 8.4
        '''
        # o3d.io.write_point_cloud(f'/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/seven/6/{time.time()}.pcd', pcd)

        # 首先进行裁剪
        pcd1 = crop_by_bound(pcd, [-100,-1.5,7.4],[100,19,7.6])
        pcd2 = crop_by_bound(pcd, [-100,-1.5,8.4],[100,19,8.6])
        pcd3 = crop_by_bound(pcd, [-100,-1.5,9.4],[100,19,9.6])
        print('----',len(pcd1.points),len(pcd2.points),len(pcd3.points) )

        
        if (len(pcd1.points) > 30 
            and len(pcd2.points) > 30 
            # and len(pcd1.points) > 30  
            ):
            # o3d.io.write_point_cloud(
            #     f'/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/heigh_container_data/yes/{time.time()}.pcd',
            #     pcd)
            # print("检测到七层箱！！！！！！！！！！！！")
            return True
        else:
            # print('无七层箱。。。。。。。。。。。。。。')
            # o3d.io.write_point_cloud(
            #     f'/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/heigh_container_data/no/{time.time()}.pcd',
            #     pcd)
            return False






    




    