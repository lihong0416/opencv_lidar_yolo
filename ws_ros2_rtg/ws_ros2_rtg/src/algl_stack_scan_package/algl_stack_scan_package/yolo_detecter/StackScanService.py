from ultralytics import YOLO
import open3d as o3d
import numpy as np
import cv2
from typing import Tuple, Optional
import multiprocessing as mp
from typing import Dict, Any
import time
import traceback



class LidarCameraProjector:
    def __init__(self,
                 T_lidar_to_cam: np.ndarray,
                 K: np.ndarray,
                 DIST_COEFFS: np.ndarray,
                 w: int,
                 h: int):
        """
        LiDAR-Camera 投影工具类
        
        参数:
            T_lidar_to_cam: 4x4 雷达到相机的变换矩阵
            K: 3x3 相机内参矩阵
            DIST_COEFFS: 畸变系数 (k1,k2,p1,p2[,k3[,k4,k5,k6]])
            w: 图像宽度
            h: 图像高度
        """
        self.T_lidar_to_cam = T_lidar_to_cam.astype(np.float32)
        self.K = K.astype(np.float32)
        self.DIST_COEFFS = DIST_COEFFS.astype(np.float32)
        self.w = w
        self.h = h
        
        # 计算去畸变后的新相机矩阵
        self.new_K, _ = cv2.getOptimalNewCameraMatrix(
            self.K, self.DIST_COEFFS, (self.w, self.h), alpha=0
        )
        
        # 预计算去畸变映射
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.DIST_COEFFS, np.eye(3), self.new_K, (w, h), cv2.CV_32FC1
        )
    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """
        对图像进行去畸变处理
        
        参数:
            image: 原始图像
            
        返回:
            去畸变后的图像
        """
        return cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR)
    def _transform_points(self, points: np.ndarray, T: np.ndarray) -> np.ndarray:
        """
        将点云从一个坐标系转换到另一个坐标系
        """
        pts_h = np.hstack((points, np.ones((points.shape[0], 1))))  # N x 4
        pts_cam = (T @ pts_h.T).T  # N x 4
        return pts_cam[:, :3]

    def project_points(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        将LiDAR点云投影到指定的图像平面的box区域内
        
        参数:
            points: Nx3 点云坐标 (x,y,z)
            box: 可选，指定矩形框 (x1, y1, x2, y2)
            
        返回:
            (projected, points_cam, valid,)
            projected: Nx2 投影后的图像坐标 (u,v)
            points_cam: Nx3 相机坐标系下的点云 (X_cam, Y_cam, Z_cam)
            valid: N 维布尔数组，表示哪些点在box之内
        """
        # 转换到相机坐标系
        points_cam = self._transform_points(points, self.T_lidar_to_cam)
        
        # 投影到图像平面
        projected, _ = cv2.projectPoints(
            points_cam,
            np.zeros(3),  # rvec (无旋转)
            np.zeros(3),  # tvec (已包含在T_lidar_to_cam中)
            self.new_K,
            np.zeros(5)  # 不使用畸变系数(图像已校正)
        )
        
        # 转换为Nx2数组
        projected = projected.reshape(-1, 2)
        
        # 计算mask
        valid = (
            (projected[:, 0] >= 0) & 
            (projected[:, 0] < self.w) & 
            (projected[:, 1] >= 0) & 
            (projected[:, 1] < self.h) & 
            (points_cam[:, 2] > 0)  # z>0表示在相机前方
        )

        
        return points_cam, projected, valid

    def visualize_point_cloud_projection(self, 
                                       image: np.ndarray, 
                                       points: np.ndarray, 
                                       point_size: int = 2, 
                                       point_color: Tuple[int, int, int] = (0, 255, 0),
                                       show_depth: bool = True) -> np.ndarray:
        """
        可视化点云在图像上的投影
        
        参数:
            image: 原始图像 (将被去畸变)
            points: Nx3 点云坐标
            point_size: 点的大小
            point_color: 点的颜色 (BGR格式)
            show_depth: 是否显示深度值
            
        返回:
            带有点云投影的可视化图像
        """
        # 去畸变图像
        undistorted = self.undistort_image(image)
        vis_img = undistorted.copy()
        
        # 投影点云
        points_cam, projected, valid = self.project_points(points)
        projected = projected[valid]
        points_cam = self._transform_points(points, self.T_lidar_to_cam)[valid]
        
        # 绘制点
        for (u, v), z in zip(projected, points_cam[:, 2]):
            cv2.circle(vis_img, (int(u), int(v)), point_size, point_color, -1)
            if show_depth:
                cv2.putText(vis_img, f"{z:.1f}m", (int(u)+5, int(v)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, point_color, 1)
        
        return vis_img



class FrameCal:
    def __init__(self,
                 T_lidar_to_cam: np.ndarray,
                 K: np.ndarray,
                 DIST_COEFFS: np.ndarray,
                 w: int,
                 h: int,
                 yolo_model_path: str):
        
        self.projector = LidarCameraProjector(
            T_lidar_to_cam,
            K,
            DIST_COEFFS,
            w,
            h
        )

        self.cntr_det = YOLO(yolo_model_path).to('cuda:0')


    
    def process_frame(self, data_frame):
        '''
        Args
            data_frame = { 
                'img': 图片 cv2.rgb
                'points': 点云坐标 np.array
                'plc': plc数据
            }
        Return
             cntrs_pos[]
                {
                "size": 集装箱类型
                "container_pos": [trans_cntr_trolley_pos, cntr_gantry_pos, trans_cntr_hoist_pos],
                'left_height': 左端高度
                'right_height': 右端高度
                }
        '''
        # TODO 双二十左/右 需要特殊处理
        
        cntrs_pos = []

        # 图片正畸
        img_undistorted = self.projector.undistort_image(data_frame['img'])

        # 将点云转换到相机坐标系
        points = data_frame['points']
        points_cam, projected, valid = self.projector.project_points(points)
        # 原点云，相机点云，像素点
        points = points[valid]
        points_cam = points_cam[valid]
        projected = projected[valid]

        # 检测集装箱
        det_result = self.cntr_det(img_undistorted, verbose=False)[0]

        # 使用 plot() 生成带检测结果的图像
        img_with_detections = det_result.plot()  # 返回的是一个 numpy 数组 (BGR格式)

        # 保存图片（使用 OpenCV）
        output_path = "/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/test_data/register/cur.png"
        cv2.imwrite(output_path, img_with_detections)



        boxes = det_result.boxes.xyxy.cpu().numpy()  # [x1,y1,x2,y2]
        confs = det_result.boxes.conf.cpu().numpy()
        cls_ids = det_result.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(boxes, confs, cls_ids):
            
            x1, y1, x2, y2 = box
            u_center = (x1 + x2) / 2
            v_center = (y1 + y2) / 2
            # 只取中间的几排
            if x1 > 1920  or x2 < 1920:
                continue
            ratio_valid, ratio_type = self._is_box_valid(x1,y1,x2,y2, conf)
            if not ratio_valid:

                continue
            
            size = det_result.names[cls_id]
            

            box_points_cam = self._get_points_in_box(points_cam, projected, x1, y1, x2, y2)
            if len(box_points_cam) == 0:
                print("无有效点云")
                continue  # 无有效点云则跳过

            z_median = np.median(box_points_cam[:, 2])

            ### 计算三维坐标
            
            # 通过检测框中心反推3D位置（假设集装箱在地面）
            fx = self.projector.new_K[0, 0]
            fy = self.projector.new_K[1, 1]
            cx = self.projector.new_K[0, 2]
            cy = self.projector.new_K[1, 2]
            
            x_cam = (u_center - cx) * z_median / fx
            y_cam = (v_center - cy) * z_median / fy
            z_cam = z_median
            
            

            cntrs_pos.append({
                "size": size,
                "container_pos": [x_cam, y_cam, z_cam],
                'left_height': 17.6,
                'right_height': 17.6
            })
        # print(cntrs_pos)
        
        return cntrs_pos


    def _get_points_in_box2(self, points_cam, projected, x1, y1, x2, y2):
        """
        从相机坐标系下的点云中筛选出：
        1. 位于2D边界框内的点
        2. 与框内点Y坐标相同但X坐标更小的点（左侧）
        3. 与框内点Y坐标相同但X坐标更大的点（右侧）
        
        参数:
            points_cam: numpy.ndarray, 形状 (N, 3), 相机坐标系下的点云 (X_cam, Y_cam, Z_cam)
            projected: numpy.ndarray, 形状 (N, 2), 投影到图像平面的点云坐标 (u, v)
            x1, y1, x2, y2: 边界框的左上角和右下角像素坐标
        
        返回:
            dict: 包含三个键值对:
                - 'in_box': 边界框内的点云 (M, 3)
                - 'left': 与框内点Y相同但X更小的点 (K, 3)
                - 'right': 与框内点Y相同但X更大的点 (L, 3)
        """
        if len(points_cam) == 0:
            return {
                'in_box': np.empty((0, 3), dtype=np.float32),
                'left': np.empty((0, 3), dtype=np.float32),
                'right': np.empty((0, 3), dtype=np.float32)
            }
        
        # 基本筛选条件：点在相机前方
        valid = points_cam[:, 2] > 0
        
        # 筛选边界框内的点
        in_box_cond = (
            (projected[:, 0] >= x1) & 
            (projected[:, 0] <= x2) & 
            (projected[:, 1] >= y1) & 
            (projected[:, 1] <= y2) &
            valid
        )
        
        points_in_box = points_cam[in_box_cond]
        
        if len(points_in_box) == 0:
            return {
                'in_box': np.empty((0, 3), dtype=np.float32),
                'left': np.empty((0, 3), dtype=np.float32),
                'right': np.empty((0, 3), dtype=np.float32)
            }
        
        # 获取框内点的Y坐标范围（考虑浮点误差）
        y_min = np.min(points_in_box[:, 1]) - 1e-5
        y_max = np.max(points_in_box[:, 1]) + 1e-5
        
        # 获取框内点的X坐标范围
        x_min = np.min(points_in_box[:, 0])
        x_max = np.max(points_in_box[:, 0])
        
        # 筛选条件：
        # 1. 与框内点Y坐标相同（在y_min和y_max之间）
        # 2. 在相机前方
        y_in_range = (points_cam[:, 1] >= y_min) & (points_cam[:, 1] <= y_max) & valid
        
        # 左侧点：Y相同但X更小
        left_cond = (points_cam[:, 0] < x_min) & y_in_range
        
        # 右侧点：Y相同但X更大
        right_cond = (points_cam[:, 0] > x_max) & y_in_range
        
        return {
            'in_box': points_in_box,
            'left': points_cam[left_cond],
            'right': points_cam[right_cond]
        }

    def _is_box_valid(self, x1, y1, x2, y2, confidence = 0):
        """
        判断检测到的集装箱比例是否合理，并自动分类（20'/40'/45'）。
        
        参数:
            x1, y1, x2, y2: 边界框坐标（像素单位）
            confidence: 检测置信度
        
        返回:
            tuple: (is_valid, container_type)
                - is_valid (bool): 比例是否合理
                - int: 20, 40, 45 或 0
        """
        # TODO 箱子很有可能看不全
        return True, 0


        # 计算边界框的宽高（像素）
        width = x2 - x1
        height = y2 - y1
        
        # 避免除零错误
        if height == 0:
            return False, 0
        
        # 计算长宽比（length/height）
        aspect_ratio = width / height

        # 定义标准集装箱的长宽比范围（基于ISO标准）
        # 注：实际比例可能因视角（如透视畸变）略有变化，需根据实际数据调整阈值
        CONTAINER_RATIOS = {
            20: (2.0, 3.0),   # 20ft 标准比例 ~2.48
            40: (4, 6),   # 40ft 标准比例 ~5.0
            # 45: (5.0, 6.5)    # 45ft 标准比例 ~5.62 TODO: 45F箱
        }

        # 判断比例是否在合理范围内
        container_type = 0
        for cntr_tpye, (min_ratio, max_ratio) in CONTAINER_RATIOS.items():
            if min_ratio <= aspect_ratio <= max_ratio:
                container_type = cntr_tpye
                break

        # 如果比例不在任何已知范围内，则认为无效
        is_valid = (container_type != 0)
        
        return is_valid, container_type


    def _get_points_in_box(self, points_cam, projected, x1, y1, x2, y2):
        """
        从相机坐标系下的点云中筛选出位于2D边界框内的点。
        参数:
            points_cam: numpy.ndarray, 形状 (N, 3), 相机坐标系下的点云 (X_cam, Y_cam, Z_cam)。
            x1, y1, x2, y2: 边界框的左上角和右下角像素坐标。
        返回:
            numpy.ndarray, 形状 (M, 3), 边界框内的点云。
        """
        # 检查输入有效性
        if len(points_cam) == 0:
            return np.empty((0, 3), dtype=np.float32)

        in_box = (
                (projected[:, 0] >= x1) & 
                (projected[:, 0] <= x2) & 
                (projected[:, 1] >= y1) & 
                (projected[:, 1] <= y2) & 
                (points_cam[:,2] > 0)
            )
        points_in_box = points_cam[in_box]

        
        return points_cam[in_box] 
    

class StackScanCal:
    def __init__(self):
        self.frameCal = FrameCal(
            T_lidar_to_cam=np.array([
                [0,             0,              1,       2.16],
                [0,             -1,             0,       0.239988],
                [1,             0,              0,       -1.31812],
                [0,             0,              0,       1]
            ]),
            K=np.array([
                [2.37430926e+03, 0.00000000e+00, 1.89364382e+03],
                [0.00000000e+00, 2.37617164e+03, 1.04126207e+03],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float64),
            DIST_COEFFS=np.array(
                [-4.41075573e-01,
                2.66175603e-01,
                4.11806547e-05,
                -6.62017879e-05,
                -1.00636169e-01],
            dtype=np.float32),
            w=3840,
            h=2610,
            yolo_model_path=r'/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/yolo_detecter/best.pt'
        )

        

        self.ROW_POSITION_REFERENCE = np.array(
            [0.54, 3.51, 6.47, 9.28, 12.03, 14.91, 17.87]
        )

        self.res = {}


    def renew_result(self, points, img, plc_info):
        frame_res = self.frameCal.process_frame({
            'points': points,
            'img': img,
            'plc': plc_info
        })
        
        for res in frame_res:
            
            trolley_pos = plc_info['trolley_pos']
            gantry_direction_pos, trolley_direction_pos, height = self._convert_pos(res['container_pos'], trolley_pos)
            size = res['size']
            left_height = 0
            right_height = 0



            # 判断是第几排的数据，更新
            row_index = self._get_row_index(trolley_direction_pos)
            if(row_index == -1):
                print('集装箱位置不在参考范围')
                continue
            
            self.res[f'{row_index}'] = {
                'size': size,
                'gantry_direction_pos': gantry_direction_pos,
                'trolley_direction_pos': trolley_direction_pos,
                'height': height,
                'left_height': left_height,
                'right_height': right_height
            }
        


    def get_result(self):

        return self.res

    def _convert_pos(self, pos, trolley_pos):
        '''
        将集装箱坐标从相机坐标系转换到需要的形式
        '''
        gantry_direction_pos = -pos[0]
        trolley_direction_pos = trolley_pos - pos[1] + 3.94
        height = 24.3 - pos[2]

        return gantry_direction_pos, trolley_direction_pos, height


    def _get_row_index(self, trolley_pos, max_threshold=30):
        distances = np.abs(self.ROW_POSITION_REFERENCE - trolley_pos)
        min_idx = np.argmin(distances)
        
        # 检查最小距离是否在允许范围内
        return min_idx if distances[min_idx] <= max_threshold else -1
                

class StackScanService:
    def __init__(self):
        mp.set_start_method('spawn', force=True)
        self._queue_size = 0
        self._input_queue = mp.Queue(maxsize=5)
        self._latest_result = mp.Manager().dict()
        self._worker = mp.Process(
            target=self._worker_main,
            args=(self._input_queue, self._latest_result),
            daemon=True
        )
        self._worker.start()
        print(f"启动堆场扫描计算进程 (PID: {self._worker.pid})")

    def get_result(self) -> Dict[str, Any]:
        """获取最新结果（非阻塞，返回副本）"""
        return self._latest_result.copy()  # 注意：返回副本避免外部修改影响共享数据

    def input_data(self, data: Dict[str, Any]):
        points, img, plc_info = data.get('points'), data.get('img'), data.get('plc_info')
        if self._queue_size >= 5:
            self._input_queue.get()
        self._input_queue.put((points, img, plc_info))



    @staticmethod
    def _worker_main(input_queue: mp.Queue, shared_dict: Dict[str, Any]):
        """工作进程主循环"""
        
        
        scanner = StackScanCal()
        
        while True:
            try:
                # 阻塞获取数据（最长等待1秒）
                data = input_queue.get()
                points, img, plc_info = data
                
                # 处理数据
                scanner.renew_result(points, img, plc_info)
                result = scanner.get_result()
                # print("计算成功")
                shared_dict.update(result)  # Manager.dict() 自带线程安全
            except Exception as e:
                print("=== 计算进程发生错误 ===")
                print(f"错误信息: {e}")  # 打印错误信息
                traceback.print_exc()

                continue








