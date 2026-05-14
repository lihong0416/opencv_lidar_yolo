import time
import math
import copy
import numpy as np
import traceback
from typing import Union, Dict

from queue import Empty, Full
from multiprocessing import Queue, Process

from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru import logger
from loguru._logger import Logger as _Logger

from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_msgs.msg import PointCloud2
from open3d import open3d as o3d

import algl_side_safety_package.services.truck_topcenter_service as ttcs
import algl_side_safety_package.process_utils.pointcloud_accumulator as pcac
    
from py_common_package.system.freq_controller import FreqController
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum


config = get_algl_config("_pointcloud")
lidarChannel = config.TRANSFORM_CONFIG
trolleyYParams = config.TROLLEY_CONFIG

POSITION_DELTA = trolleyYParams["position_delta"] # np.array([13.550656731272701, -0.289, 0.0842445916])
TROLLEY_POSITION_RANGE = trolleyYParams["position_range"] # [0.408, 13.962]


x_limit_range = [0.1, 4.455] # X轴检测范围
offset = - 1.015 * 0.5 + 0.055 # A挂车主梁偏移（主梁之间的距离）
offset2 = - 1.140 * 0.5 + 0.06  # B挂车主梁偏移（主梁之间的距离）
side_width = 0.18  # 导板宽度（多少不影响逻辑）
side_height = 1.3  # 导板检测高度
side_length = 1.5  # 导板长度（不太重要的）
side_distance = 2.70  # 导板之间距离
container_width = 2.438  # 集装箱宽度
plane_threshold = 0.03 # 平面厚度限制

detect_20ft_container_range = [-9.05, -3.60] # 40ft 检测区域
detect_40ft_container_range = [-14, -0.5] # 20ft 检测区域
LiDAR_coordinates_y = [0, -3.5152101, -9.50237303, -13.051514558]




class PointcloudSmashProcess(Process):
    def __init__(self, input_queue:Queue, output_queue:Queue):
        super().__init__(daemon=True)
        self.input_queue = input_queue
        self.output_queue = output_queue
        # self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        
    def run(self):
        self.logger: _Logger = logger.bind(module='PointcloudSmashProcess') # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
                sink=f"./node_logs/PointcloudSmashProcess/PointcloudSmashProcess.log",
                format=log_format,
                rotation="1 day",
                retention="30 days",
                level="INFO",
                filter=lambda record: record["extra"].get("module")=="PointcloudSmashProcess"
            )
        self.logger.info("init process")

        fc = FreqController(0.1)
        
        while True:
                  
            try:
                fc.update()
                
                (data, truck_obb, z_max, spreader_h, spreader_size_type) = self.input_queue.get()
                
                new_obb = o3d.geometry.OrientedBoundingBox(
                    center=truck_obb["center"],
                    R=truck_obb["R"],
                    extent=truck_obb["extent"]
                )
    
                # res_list = self.fya_daoban_detector.infer([img])[0]
                is_safety = self._detect_frame_loop(data, new_obb, z_max, spreader_h, spreader_size_type)
                
                self.output_queue.put(is_safety)
                
                # if self.ALGL_CONFIG.DEBUG: 
                #     debug_img = copy.deepcopy(img)
                #     self._draw_detection_results(debug_img, res_list, "c22")
                #     # debug_img = cv2.resize(debug_img, (1750, 750))
                #     cv2.imwrite('./debug_img_save/side_safety/c22_board_smash_det.jpg', debug_img)

                # self.logger.info(f"{time.time()}, {res_list}, {cntr_type}, {spreader_h}, {is_tall}")

            except Empty:
                self.logger.error(traceback.format_exc())
            except Full:
                self.output_queue.get(timeout=0.05)
                self.output_queue.put(is_safety, timeout=0.05)
            except:
                self.logger.error(traceback.format_exc())
                continue
            finally:
                continue
            
    def _reset(self):
        pass
        
    def _detect_frame_loop(self, data: Dict[str, np.ndarray], 
                           truck_obb: o3d.geometry.OrientedBoundingBox, z_max: float, 
                           spreader_h: float, spreader_size_type: SpreaderSizeEnum):
        """防压导板单帧检测逻辑（使用Worker检测结果）"""
        try:           
            self.logger.info(f"smash process {spreader_h} {spreader_size_type}")
      
            det_obb = truck_obb
            direction = det_obb.R[:2, 0]
            x, y, z = det_obb.center

            
            side_obb1 = None
            side_obb2 = None
            side_obb3 = None
            side_obb4 = None
        
        
            # 估计防压导板位置
            p1 = (x, y)
            p2 = (0, LiDAR_coordinates_y[0])
            intersect, point, t1, t2 = pcac.rays_intersection_2d_simple(p1, direction, p2, (1, 0))
            
            # if intersect:
            #     print(f"射线相交于点: [{point[0]:.3f}, {point[1]:.3f}]")
            #     # print(f"t1={t1:.3f}, t2={t2:.3f}")
            #     # print(f"验证: p1 + t1*n1 = {p1 + t1 * np.array(direction)}")
            #     # print(f"验证: p2 + t2*n2 = {p2 + t2 * np.array((1, 0))}")
            # else:
            #     print("射线不相交")

            p1 = (x, y)
            
            if spreader_size_type == SpreaderSizeEnum.SIZE_40:
                # 40ft 兴趣区
                p2 = (0, LiDAR_coordinates_y[1])
            elif spreader_size_type == SpreaderSizeEnum.SIZE_20:
                # 20ft 兴趣区
                p2 = (0, (LiDAR_coordinates_y[1] + LiDAR_coordinates_y[2])*0.5)
                
            intersect, point, t1, t2 = pcac.rays_intersection_2d_simple(p1, direction, p2, (1, 0))

            # if intersect:
            #     print(f"射线相交于点: [{point[0]:.3f}, {point[1]:.3f}]")
            #     # print(f"t1={t1:.3f}, t2={t2:.3f}")
            #     # print(f"验证: p1 + t1*n1 = {p1 + t1 * np.array(direction)}")
            #     # print(f"验证: p2 + t2*n2 = {p2 + t2 * np.array((1, 0))}")
            # else:
            #     print("射线不相交")
                
            # 估计防压导板位置
            obstacle_obb = copy.deepcopy(det_obb)
            obstacle_obb.extent = (side_length, truck_obb.extent[1], truck_obb.extent[2])
            obstacle_obb.center = (point[0], point[1], 0)

            side_obb1 = pcac.create_obb_from_obb(obstacle_obb,
                                            [0, side_distance * 0.5 + side_width * 0.5, side_height * 0.5],
                                            side_width, side_height)
            side_obb2 = pcac.create_obb_from_obb(obstacle_obb, [0, -side_distance * 0.5 - side_width * 0.5,
                                                        side_height * 0.5], side_width, side_height)

            side_obb1.color = (0, 0, 1)
            side_obb2.color = (0, 0, 1)

            
            # 估计防压导板位置
            p1 = (x, y)
            p2 = (0, LiDAR_coordinates_y[2])
            intersect, point, t1, t2 = pcac.rays_intersection_2d_simple(p1, direction, p2, (1, 0))

            # if intersect:
            #     print(f"射线相交于点: [{point[0]:.3f}, {point[1]:.3f}]")
            # else:
            #     print("射线不相交")

            obstacle_obb.center = (point[0], point[1], 0)

            side_obb3 = pcac.create_obb_from_obb(obstacle_obb,
                                            [0, side_distance * 0.5 + side_width * 0.5, side_height * 0.5],
                                            side_width, side_height)
            side_obb4 = pcac.create_obb_from_obb(obstacle_obb, [0, -side_distance * 0.5 - side_width * 0.5,
                                                        side_height * 0.5], side_width, side_height)


            
            # 估计防压导板位置
            p1 = (x, y)
            p2 = (0, LiDAR_coordinates_y[3])
            intersect, point, t1, t2 = pcac.rays_intersection_2d_simple(p1, direction, p2, (1, 0))

            # if intersect:
            #     print(f"射线相交于点: [{point[0]:.3f}, {point[1]:.3f}]")
            # else:
            #     print("射线不相交")
                                
            if spreader_h > 7.5:
                return 1
            
            if spreader_size_type == SpreaderSizeEnum.SIZE_40:
                # 40ft
                if spreader_h < 4.7:
                    return 1
            elif spreader_size_type == SpreaderSizeEnum.SIZE_20:
                # 20ft
                if spreader_h < 4.4:
                    return 1
                        
            upper_pcds = []
            
            for key in ["6", "7", "8"]:
                if key in data and key in lidarChannel:
                    channel = lidarChannel[key]
                    points: np.ndarray  = data[key]
                    mask1 = points[:, 0] <= 10
                    raw_pcd = o3d.geometry.PointCloud()
                    raw_pcd.points = o3d.utility.Vector3dVector(points[mask1])
                    raw_pcd.transform(channel.transform)

                    # 第二次过滤
                    points_transformed = np.asarray(raw_pcd.points)
                    x_coords = points_transformed[:, 0]
                    mask2 = (points_transformed[:, 2] > -1.2) & (x_coords > x_limit_range[0]) & (x_coords < x_limit_range[1])
                    
                    # if key == "6":
                    #     mask2 = mask2 & (points_transformed[:, 1] < -0.5)
                        
                    pcd_final = raw_pcd.select_by_index(np.where(mask2)[0])
                    if len(pcd_final.points) > 10: 
                        pcd_final, _ = pcd_final.remove_radius_outlier(nb_points=5, radius=0.05)
                        upper_pcds.append(pcd_final)
            
            # 合并上层点云 
            
            merge_pcd = pcac.merge_pointcloud(upper_pcds)
            if merge_pcd is None:
                return 1

            points_transformed = np.asarray(merge_pcd.points)
            
            # 对于兴趣区裁剪
            x_coords = points_transformed[:, 1]
            if spreader_size_type == SpreaderSizeEnum.SIZE_40:
                # 40ft 兴趣区
                mask2 = (detect_40ft_container_range[0] < x_coords) & (x_coords < detect_40ft_container_range[1])
            elif spreader_size_type == SpreaderSizeEnum.SIZE_20:
                # 20ft 兴趣区
                mask2 = (detect_20ft_container_range[0] < x_coords) & (x_coords < detect_20ft_container_range[1])
        
            merge_filtered_pcd = merge_pcd.select_by_index(np.where(mask2)[0])
            
            upper_pcd = pcac.bottom_from_z_histogram(merge_filtered_pcd, z_min=z_max)
            
            det_obb = None
            fixed_obb = None
    
            if upper_pcd is not None:
                
                aabb = upper_pcd.get_axis_aligned_bounding_box()
                min_bound = aabb.get_min_bound()
                max_bound = aabb.get_max_bound()
        
                # pcd2 = create_colored_point_cloud(upper_pcd, [0, 1, 0])
                # vis_pcds.append(pcd2)
                self.logger.info(f"AABB {min_bound}, {max_bound}, {spreader_h}")

                result, new_obb = pcac.box_with_truck_direction(upper_pcd, truck_obb.R)

                if result is True:
                    
                    det_obb = new_obb
                    
                    if container_width > det_obb.extent[1]:
                        # 补全集装箱宽度
                        if 0.32 > det_obb.extent[2]:
                            fixed_obb = pcac.fix_container_width_keep_left(det_obb, container_width)
                            fixed_obb = pcac.move_obb_secondary(fixed_obb, -0.06)

                        else:
                            fixed_obb = pcac.fix_container_width_keep_right(det_obb, container_width)
                            fixed_obb = pcac.move_obb_secondary(fixed_obb, -0.01)
                    else:
                        fixed_obb = pcac.fix_container_width_keep_right(det_obb, container_width)
                        fixed_obb = pcac.move_obb_secondary(fixed_obb, -0.01)
                        
            else:
                self.logger.info(f"No upper_pcd {spreader_h}")
            
            if fixed_obb is not None:
                
            
                if spreader_size_type == SpreaderSizeEnum.SIZE_40:
                    # 40ft 兴趣区
                    # 调整包围盒子大小
                    if pcac.obb_intersect(fixed_obb, side_obb1):
                            self.logger.warning(f"后电气房碰撞 {spreader_h}")
                            return 0
                        
                    if pcac.obb_intersect(fixed_obb, side_obb2):
                            self.logger.warning(f"后动力房碰撞 {spreader_h}")
                            return 0
                        
                    if pcac.obb_intersect(fixed_obb, side_obb3):
                            self.logger.warning(f"前电气房碰撞 {spreader_h}")
                            return 0

                    if pcac.obb_intersect(fixed_obb, side_obb4):
                            self.logger.warning(f"前动力房碰撞 {spreader_h}")
                            return 0

                elif spreader_size_type == SpreaderSizeEnum.SIZE_20:
                    if pcac.obb_intersect(fixed_obb, side_obb1):
                            self.logger.warning(f"电气房碰撞 {spreader_h}")
                            return 0
                        
                    if pcac.obb_intersect(fixed_obb, side_obb2):
                            self.logger.warning(f"动力房碰撞 {spreader_h}")
                            return 0
            
            return 1

        except Exception as e:
            self.logger.error(f"防压导板检测错误: {traceback.format_exc()}")
            
            

class PointcloudTruckProcess(Process):
    def __init__(self, input_queue:Queue, output_queue:Queue):
        super().__init__(daemon=True)
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.top_pc = pcac.PointCloudAccumulator(window_size=75)
        self.side_pc = pcac.PointCloudAccumulator(window_size=25)
        self.debugId = 0
        # 导板估计器
        self.estimator = ttcs.SidePlaneEstimator({
            # 法向估计
            "normal_radius": 0.1,
            "normal_max_nn": 25,
            # 法向角度阈值
            "theta_deg": 5,
            # X 方向筛选
            "x_max": 4.45,
            # 连通分支
            "connect_radius": 0.1,
            "min_yz_area": 0.1,
            # 底部高度
            "bottom_height": 0.03
        })
        # self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.req_id = 0
        self.plane_obb = None #集卡车板方向
        self.truck_obb = None #集卡中心及方向
        self.z_max = 0
        
    def run(self):
        self.logger: _Logger = logger.bind(module='PointcloudTruckProcess') # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
                sink=f"./node_logs/PointcloudTruckProcess/PointcloudTruckProcess.log",
                format=log_format,
                rotation="1 day",
                retention="30 days",
                level="INFO",
                filter=lambda record: record["extra"].get("module")=="PointcloudTruckProcess"
            )
        self.logger.info("init process")

        fc = FreqController(0.04)
        
        while True:
                  
            try:
                
                if self.input_queue.qsize() == 0:
                    fc.update()
                    continue     

                (data, req_id, tag, spreader_size_type, hoist_height, hoist_velocity, trolley_pos, trolley_velocity) = self.input_queue.get()
                
                # res_list = self.fya_daoban_detector.infer([img])[0]
                is_complete = self._detect_frame_loop(data, req_id, spreader_size_type, hoist_height, hoist_velocity, trolley_pos, trolley_velocity)
                
                truck_obb = self.truck_obb
                
                if (is_complete and truck_obb is not None):
                    self.output_queue.put({
                        "req_id": req_id,
                        "is_complete": is_complete,
                        "truck_obb": {
                            "center": truck_obb.center.tolist(),
                            "R": truck_obb.R.tolist(),
                            "extent": truck_obb.extent.tolist()
                        },
                        "z_max": self.z_max,
                    })
                # if self.ALGL_CONFIG.DEBUG: 
                #     debug_img = copy.deepcopy(img)
                #     self._draw_detection_results(debug_img, res_list, "c22")
                #     # debug_img = cv2.resize(debug_img, (1750, 750))
                #     cv2.imwrite('./debug_img_save/side_safety/c22_board_smash_det.jpg', debug_img)

                # self.logger.info(f"{time.time()}, {res_list}, {cntr_type}, {spreader_h}, {is_tall}")

            except Empty:
                self.logger.error(traceback.format_exc())
            except Full:
                
                truck_obb = self.truck_obb
                
                if (is_complete and truck_obb is not None):
                    self.output_queue.get(timeout=0.05)
                    self.output_queue.put({
                        "req_id": req_id,
                        "is_complete": is_complete,
                        "truck_obb": {
                            "center": truck_obb.center.tolist(),
                            "R": truck_obb.R.tolist(),
                            "extent": truck_obb.extent.tolist()
                        },
                        "z_max": self.z_max,
                    })
            except:
                self.logger.error(traceback.format_exc())
                continue
            finally:
                continue
            
    def _reset(self):
        self.top_pc.clear()
        self.side_pc.clear()
        self.plane_obb = None
        self.truck_obb = None
        self.z_max = 0
        
    def _detect_frame_loop(self, data: Dict[str, np.ndarray], req_id: int, spreader_size_type: SpreaderSizeEnum, hoist_height: float, hoist_velocity: float, trolley_pos: float, trolley_velocity: float):
        """集卡检测逻辑（使用Worker检测结果）"""
        
        try:
            self.logger.info(f"truck process h_pos: {hoist_height} t_pos: {trolley_pos} hv: {hoist_velocity} tv: {trolley_velocity}")
            
            if (self.req_id != req_id):
                self._reset()
                self.req_id = req_id
                
            lower_pcd = None
            
            if hoist_height < 7.5:
                return 0
            
            
            if self.side_pc.isReady() is False:
                cloudpoints = []
                for key in ["6", "7", "8"]:
                    if key in data and key in lidarChannel:
                        channel = lidarChannel[key]
                        points: np.ndarray  = data[key]
                        
                        # 过滤远处点云
                        mask1 = points[:, 0] <= 10
                        raw_pcd = o3d.geometry.PointCloud()
                        raw_pcd.points = o3d.utility.Vector3dVector(points[mask1])
                        raw_pcd.transform(channel.transform)

                        # 第二次过滤
                        points_transformed = np.asarray(raw_pcd.points)
                        x_coords = points_transformed[:, 0]
                        mask2 = (points_transformed[:, 2] > -1.2) & (x_coords > x_limit_range[0]) & (x_coords < x_limit_range[1])
                
                        pcd_final = raw_pcd.select_by_index(np.where(mask2)[0])
                        if len(pcd_final.points) > 10: 
                            pcd_final, _ = pcd_final.remove_radius_outlier(nb_points=5, radius=0.1)
                            cloudpoints.append(pcd_final)
            
                frame_pc = pcac.merge_pointcloud(cloudpoints)
                if frame_pc is not None:
                    self.side_pc.add_frame(frame_pc)
            
            
            if self.top_pc.isReady() is False and abs(trolley_velocity) < 0.15 and abs(hoist_height) > 15.0:
                cloudpoints2 = []
                self.debugId = self.debugId + 1
                # 相对小车的位置变换
                diff = (trolley_pos - TROLLEY_POSITION_RANGE[1]) / (TROLLEY_POSITION_RANGE[1] - TROLLEY_POSITION_RANGE[0])
                for key in ["1", "2", "3", "4"]:
                    if key in data and key in lidarChannel:
                        channel = lidarChannel[key]
                        points: np.ndarray  = data[key]
                        
                        transform = channel.transform
                        if transform is not None:
                            
                            # 相对小车移动
                            T = transform.copy()
                            T[:3, 3] += diff * POSITION_DELTA
                            
                            # 过滤远处点云
                            # mask1 = points[:, 0] <= 10
                            raw_pcd = o3d.geometry.PointCloud()
                            raw_pcd.points = o3d.utility.Vector3dVector(points)
                            raw_pcd.transform(T)
                            
                            # 第二次过滤
                            # points_transformed = np.asarray(raw_pcd.points)
                            # x_coords = points_transformed[:, 0]
                            # mask2 = (points_transformed[:, 2] > -1.2) & (x_coords > x_limit_range[0]) & (x_coords < x_limit_range[1])
                    
                            match spreader_size_type:
                                case SpreaderSizeEnum.SIZE_40:
                                    truck_roi = (
                                        0.1, 4.4591,
                                        detect_40ft_container_range[0],
                                        detect_40ft_container_range[1],
                                        -0.3, 1.4046
                                    )

                                case SpreaderSizeEnum.SIZE_20:
                                    truck_roi = (
                                        0.1, 4.4591,
                                        detect_20ft_container_range[0],
                                        detect_20ft_container_range[1],
                                        -0.3, 1.4046
                                    )

                                case _:
                                    truck_roi = (
                                        0.1, 4.4591,
                                        detect_20ft_container_range[0],
                                        detect_20ft_container_range[1],
                                        -0.3, 1.4046
                                    )
                                    
                            o3d.io.write_point_cloud(f"debug/{key}/cloud_{self.debugId}_{trolley_pos}.pcd", raw_pcd)
                            
                            
                            crop_top_pcd = ttcs.crop_by_xyz(raw_pcd, truck_roi)
                            
                            if len(crop_top_pcd.points) > 10:
                                cloudpoints2.append(crop_top_pcd)
                                
                frame_pc2 = pcac.merge_pointcloud(cloudpoints2)
                if frame_pc2 is not None:
                    self.top_pc.add_frame(frame_pc2)
                    

            if self.plane_obb is None:
                
                if self.side_pc.isReady(): 
                    
                    self.logger.info("truck plane process")
                
                    start = time.perf_counter()
                    lower_pcd = self.side_pc.get_accumulated()
                    
                    if lower_pcd is not None and len(lower_pcd.points) > 10:
                        
                        # aabb = lower_pcd.get_axis_aligned_bounding_box()
                        
                        # 计算法线，过滤一遍对应法线的平面
                        _, ids = pcac.find_points_by_normals(lower_pcd, [1, 0, 0])
                        normals = lower_pcd.select_by_index(ids)

                        # 聚类寻找主梁
                        best, direction, _ = pcac.find_longest_plane(normals, dist_thresh=0.001)
                        
                        if (best is not None and direction is not None):
                                
                                # 获得包围盒子
                                det_obb = pcac.get_obb_from_direction(best, direction)
                                det_obb.color = (1, 0, 0)
                                plane_obb = det_obb
                                
                                
                                match spreader_size_type:
                                    case SpreaderSizeEnum.SIZE_40:
                                        # 40ft 兴趣区
                                        z_max = pcac.max_z_in_y_range_fast(lower_pcd, detect_40ft_container_range[0], detect_40ft_container_range[1])

                                    case SpreaderSizeEnum.SIZE_20:
                                        # 20ft 兴趣区
                                        z_max = pcac.max_z_in_y_range_fast(lower_pcd, detect_20ft_container_range[0], detect_20ft_container_range[1])

                                    case _:
                                        # 20ft 兴趣区
                                        z_max = pcac.max_z_in_y_range_fast(lower_pcd, detect_20ft_container_range[0], detect_20ft_container_range[1])

                                self.logger.info(f"z_max {z_max} -> 0.35")
                                z_max = min(1.0, max(0.35, z_max)) # TODO 
                                
                                
                                
                                x0, y0, z0 = det_obb.center
                                end = time.perf_counter()
                                cost_ms = (end - start) * 1000

                                self.logger.info(f"耗时: {cost_ms:.3f} ms  size: {det_obb.extent[1]}. pos: {x0:.4f}, {y0:.4f}, {z0:.4f} dir: [{direction[0]:.4f}, {direction[1]:.4f}]")

                                
                                
                                # 求集卡中心坐标，次方向上偏移offset
                                main_dir = det_obb.R[:2, 0]
                                perp_dir = np.array([-main_dir[1], main_dir[0]])
                                perp_dir /= np.linalg.norm(perp_dir)
                                x, y = (x0, y0) + perp_dir * offset

                                # 计算中心
                                p1 = (x, y)
                                p2 = (0, (LiDAR_coordinates_y[1] + LiDAR_coordinates_y[2]) * 0.5)
                                intersect, point, t1, t2 = pcac.rays_intersection_2d_simple(p1, direction, p2, (1, 0))
                                    

                                if intersect:
                                    traget_pos = (point[0] - 16.156104749984866) * (TROLLEY_POSITION_RANGE[1] - TROLLEY_POSITION_RANGE[0]) / POSITION_DELTA[0] + TROLLEY_POSITION_RANGE[1]
                                    self.logger.info(f"A集卡中心: [{point[0]:.3f}, {point[1]:.3f}] 目标 pos: {traget_pos}, 当前: {trolley_pos}, {hoist_height}")
                                
                                x, y = (x0, y0) + perp_dir * offset2

                                p1 = (x, y)
                                p2 = (0, (LiDAR_coordinates_y[1] + LiDAR_coordinates_y[2]) * 0.5)
                                intersect, point, t1, t2 = pcac.rays_intersection_2d_simple(p1, direction, p2, (1, 0))

                                if intersect:
                                    traget_pos = (point[0] - 16.156104749984866) * (TROLLEY_POSITION_RANGE[1] - TROLLEY_POSITION_RANGE[0]) / POSITION_DELTA[0] + TROLLEY_POSITION_RANGE[1]
                                    self.logger.info(f"B集卡中心: [{point[0]:.3f}, {point[1]:.3f}] 目标 pos: {traget_pos}, 当前: {trolley_pos}, {hoist_height}")
                    
                    
                                if plane_obb.extent[1] < plane_threshold:
                                    self.logger.warning(f"计算完成")
                                    self.z_max = z_max
                                    self.plane_obb = plane_obb
                                    self.direction = direction
                                    self.logger.warning(f" 顶部点云{len(self.top_pc.frames)}")
        
        
            if self.truck_obb is None:
                                    
                if self.top_pc.isReady():
                    
                    self.logger.info("truck top process")
                    
                    start = time.perf_counter()
                    
                    top_pcd = self.top_pc.get_accumulated()
                    
                    if top_pcd is not None:
                        
                        plane_obb = self.plane_obb
                        direction = self.direction
                        
                        if direction[1] < 0:
                            direction = direction * -1

                        try:
                            
                            # truck_obb.color = [1.0, 0.0, 0.0]
                            # o3d.io.write_point_cloud(f"debug/truck_{self.debugId}.pcd", top_pcd)
                            # o3d.visualization.draw_geometries([top_pcd, truck_obb])
                            # result = self.estimator.find_frame_center_roi(top_pcd, direction)
                            top_pcd = ttcs.detect_and_save_clusters(top_pcd)
                            result = self.estimator.find_center_roi_stable(top_pcd, direction)
                            
                            end = time.perf_counter()
                            cost_ms = (end - start) * 1000
                            center_line = result["center_line"]["equation"]
                            y_coordinate = (LiDAR_coordinates_y[1] + LiDAR_coordinates_y[2]) / 2
                            x_coordinate = -(y_coordinate * center_line[1] + center_line[2]) / center_line[0]
                            # center_coordinate = (x_coordinate, y_coordinate)
                            self.logger.info(f"检测坐标: {x_coordinate:.3f}, {y_coordinate:.3f} 耗时: {cost_ms:.3f} ms")
                            plane_obb.center = (x_coordinate, y_coordinate, plane_obb.center[2])
                            self.truck_obb = plane_obb
                            
                            return 1
                        except:
                            self.logger.error(traceback.format_exc())
                            return 0
                        finally:
                            pass
                                            
                   
                return 0

        except Exception as e:
            self.logger.error(f"集卡板检测错误: {traceback.format_exc()}")