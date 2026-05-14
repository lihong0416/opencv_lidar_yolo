import traceback
from algorithms_package.configs.algl_config_base import AlglGantryPositionConfig
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
# from algorithms_package.algorithms.ppocr.infer_rec import OCR_rec
import utm
import rclpy
from sensor_msgs.msg import PointCloud2
from rtg_algorithm_interfaces.msg import GantryPosMsg
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
import numpy as np
import math
from std_msgs.msg import Header
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from algl_gantry_position_package.util import KalmanFilter, YardMap, cal_vis_info
from rtg_common_package.base.camera_base import FrameStruct
from algorithms_package.algl_utils.ImageProcess import ImageProcess

class GantryPositionNode(AlgorithmServiceNodeWithExceptionReporter[AlglGantryPositionConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(3))

        m_cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 1
        # self.gantry_qos_profile = QoSProfile(depth=1)
        self.gantry_pos_publisher: Publisher = self.create_publisher(
            msg_type=GantryPosMsg,
            topic="/algl/GantryPosMsg",
            qos_profile=qos_profile_sensor_data,
            callback_group=m_cb_group,
        )

        self.timer = self.create_timer(
            timer_period_sec=0.04,
            callback=self._timer_callback,
            callback_group=m_cb_group,
        )

        self.map = YardMap(self.ALGL_CONFIG.MAP_PATH)

        self.image_process = ImageProcess()
        # self.ocr_rec = OCR_rec(ALGL_CONFIG.OCR_CONFIG)
        # self.ocr_rec.load_checkpoint()
        # self.bayid_detector = YOLOv5Detector.from_config(config_det_baynum)
        # self.lane_seg = DeeplabV3(model_path=ALGL_CONFIG.LAND_MODEL_P)
        
        self.obj_lst = [] # 算法识别结果

        # MC001
        self.plc_info: PlcRtgStatus | None = None

        self.seg_roi = self.ALGL_CONFIG.LAND_SEG_ROI
        # MC001
        self.plc_info: PlcRtgStatus | None = None
        self.agss1 = None
        self.agss2 = None    # 与plc中的信息单位不一致，mm->m
        self.theta_vis = 14.698419297948085  

        # RTK
        self.gga_data = None
        self.rmc_data = None
        self.vtg_data = None

        # 需要给出的信息
        self.block = ""
        self.bay_no = ""
        self.bay_size = 40
        self.gantry_pos = 0.0
        self.gps_position = [0.0, 0.0]
        self.gantry_deviation = 0
        self.gantry_angle = 0.0
        self.gantry_velocity = 0.0
        self.gps_state = 0

        # 卡尔曼
        self.kf = self.get_filter()



    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        pass
        # return
        # if camera_id == 38:
            # img = self.image_process.rectify_frame(frame.frame, str(camera_id))
            # cv2.imwrite("./38.jpg", img)

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        raise NotImplementedError
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        raise NotImplementedError
    
    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = plc_utils.ros_to_zmq(msg)

        self.agss1 = self.plc_info.agss1 / 1000.0  # mm to m
        self.agss2 = self.plc_info.agss2 / 1000.0  # mm to m
        
        
    def _sync_callback(self, *msgs):
        pass
    
    def _rtk_callback(self, msg: RtkMsg):
        try:
            pre_gps_state = self.gps_state
            gps_qual = msg.gga.gps_qual
            if gps_qual != 4 and gps_qual != 5:
                self.logger.warning("RTK GGA data quality now is {}, is not 4 or 5".format(msg.gga.gps_qual))
            
            if gps_qual == 4 or gps_qual == 5:
                self.gps_state = 1 # 正常
                if pre_gps_state != 1:
                    dev = self.exception_reporter.devices.get(msg.rtk_id)
                    self.exception_reporter.report_exception_solved(code=ExceptionCodeEnum.E204, detail=f"{dev.name if dev else 'RTK'} GPS quality recovered to normal ({gps_qual}).")
            else:
                if gps_qual == 0:
                    self.gps_state = 0 # 未连接
                else:
                    self.gps_state = 2 # 故障
 
                if pre_gps_state == 1:
                    dev = self.exception_reporter.devices.get(msg.rtk_id)
                    self.exception_reporter.report_exception(code=ExceptionCodeEnum.E204, detail=f"{dev.name if dev else 'RTK'} GPS quality is {gps_qual}, not normal (expected 4 or 5)")
            
            # TODO VI015 传感器状态判断

            self.gga_data = msg.gga
            self.rmc_data = msg.rmc
            self.vtg_data = msg.vtg
            # print(f"RTK GGA: {self.gga_data}, \nRMC: {self.rmc_data}, \nVTG: {self.vtg_data}")

            self.gps_position = [self.rmc_data.lon, self.rmc_data.lat] if self.rmc_data else [0.0, 0.0]

        except Exception as e:
            self.logger.error(f"Failed to process RTK message: {e}")
    
    def _laser_callback(self, msg):
        raise NotImplementedError
    
    def _final_process(self):
        # 检查传感器是否正常，当前是检查所有值是不是None，之后应该选择更好的处理方式 TODO
        check_sensor_ready = self.check_sensor_ready()
        if not check_sensor_ready:
            self.logger.warning('传感器未准备就绪，无法进行定位')
            return None
        
        position_rtk, deviation_rtk = get_rmc_info(self.rmc_data.lat, self.rmc_data.lon, self.ALGL_CONFIG)  
        position_rtk = position_rtk + self.ALGL_CONFIG.TEST_POSITION_ADD
        self.position_rtk = position_rtk
        speed_rtk = self.vtg_data.speed_k / 3.6 # km/h -> m/s
        angle_rtk = 0 # 发现当前的航向角信息误差过大，先设为0，并给一个很大的方差，也就是不依赖
        
        agss1 = self.agss1
        agss2 = self.agss2
        deviation_agss = 0.9 - (agss1 + agss2)/2
        angle_agss = math.asin((agss2 - agss1)/ self.ALGL_CONFIG.AGSS_DISTANCE)
        
        gantry_v1 = self.plc_info.gantry_velocity_1
        gantry_v2 = self.plc_info.gantry_velocity_2
        gantry_v3 = self.plc_info.gantry_velocity_3
        gantry_v4 = self.plc_info.gantry_velocity_4
        speed_plc = (gantry_v1 + gantry_v2 + gantry_v3 + gantry_v4) / 4

        # 卡尔曼滤波输入        
        # (x_rtk, y_rtk, v_rtk, theta_rtk, y_lidar, theta_lidar, theta_vis, v_plc)
        x_input = np.array([position_rtk,
                            deviation_rtk,
                            speed_rtk,
                            angle_rtk,
                            deviation_agss, 
                            angle_agss,
                            self.theta_vis - 51,
                            speed_plc
                            ], dtype=np.float32).reshape(-1, 1)
        result = self.kf.predict_and_update(x_input)
        result = result.squeeze() 
        result[0] = position_rtk # 位置直接使用rtk
        result[1] = deviation_agss
        result[3] = angle_agss

        return result # (x,y,v_x,theta)

    def _timer_callback(self):
        msg = GantryPosMsg()
        
        kf_result = self._final_process() # (x,y,v_x,theta)
        if kf_result is None:
            return
        
        gantry_position = kf_result[0].item()
        # gantry_position = self.position_rtk
        gantry_deviation = kf_result[1].item()
        gantry_angle = kf_result[3].item()

        nearest_stack_pos, nearest_stack_data, nearest_stack_id = self.map.get_nearest_stack(gantry_position)
        gantry_left_deviation, gantry_right_deviation, on_position_distance_1, on_position_distance_2 = cal_vis_info(gantry_deviation, gantry_angle)

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"gantry_pos_frame"

        msg.header = msg_header
        msg.block = nearest_stack_data['block_name'] # type: ignore
        msg.bay_no = nearest_stack_data['stack_name'] # type: ignore TODO 贝位号应该通过检测得到
        msg.bay_size = nearest_stack_data['stack_type'] # type: ignore
        msg.gantry_pos = gantry_position
        msg.gps_position = self.gps_position
        msg.gantry_deviation = int(gantry_deviation*1000)
        msg.gantry_angle = gantry_angle
        msg.gps_state = self.gps_state
        msg.bay_on_position = bool(abs(gantry_position - nearest_stack_pos) < 0.03) # 与最近的贝位位置小于3cm算是在位置上，后面应该通过其它方式 TODO
        msg.in_auto_alignment_range = bool(abs(gantry_position - nearest_stack_pos) < 1) # 与最近的贝位位置小于1m算是在自动对贝范围上，后面应该通过其它方式 TODO       
        msg.on_position_distance_1 = int(on_position_distance_1)
        msg.on_position_distance_2 = int(on_position_distance_2)
        msg.gantry_left_deviation = int(gantry_left_deviation)
        msg.gantry_right_deviation = int(gantry_right_deviation)
        msg.offset_from_bay_center = gantry_position - nearest_stack_pos
        # TODO 判断结果是否可用
        # TODO 纠偏距离超过125mm时 ， 触发上报 ， 转人工操作
        # 如果需要纠偏的水平距离超过125mm ，  msg.auto_steering_permit == False
        if abs(self.agss1-0.9) < 0.125 and abs(self.agss2-0.9) < 0.125:
            msg.auto_steering_permit = True # TODO 根据偏差or定位数值判断是否允许纠偏
        else:
             msg.auto_steering_permit = False

        msg.trust_state = 1
        self.gantry_pos_publisher.publish(msg)        
        
    def check_sensor_ready(self):
        '''
            检查传感器是否准备就绪
        '''
        if self.plc_info is None:
            self.logger.warning('未收到PLC数据')
            return False
        if self.gga_data is None or self.rmc_data is None or self.vtg_data is None:
            self.logger.warning('未收到GGA、RMC或VTG数据')
            return False
        if self.theta_vis is None:
            self.logger.warning('未收到视觉传感器数据')
            return False
        # if len(self.obj_lst) == 0:
        #     return False
        if self.gga_data.gps_qual != 4 and self.gga_data.gps_qual != 5:
            self.logger.warning(f'GGA数据质量不合格, 无法进行定位, gps_qual={self.gga_data.gps_qual}')
            return False
        
        return True

    def get_filter(self):
        '''
        获取卡尔曼滤波器
        '''

        ### 建模F, H, Q, R, P, x0, B
        '''
        状态:(x,y,v_x,theta)
        观测量：(x_rtk, y_rtk, v_rtk, theta_rtk, y_liar, theta_lidar, theta_vis, v_plc)
        '''
        dt = 0.5
        # 状态转移矩阵
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        # 观测矩阵
        H = np.array([
            [1, 0, 0, 0],  # x_rtk
            [0, 1, 0, 0],  # y_rtk
            [0, 0, 1, 0],  # v_rtk
            [0, 0, 0, 1],  # theta_rtk
            [0, 1, 0, 0],  # y_lidar
            [0, 0, 0, 1],  # theta_lidar
            [0, 0, 0, 1],  # theta_vis
            [0, 0, 1, 0]   # v_plc
        ])
        # 过程噪声协方差 Q
        Q = np.diag([0.1,  # x
                    0.1,  # y
                    0.5,  # v
                    0.05  # theta
        ]).astype(np.float32)
        # 观测噪声协方差 R
        R = np.diag([
            0.2,   # x_rtk
            1,   # y_rtk
            0.1,   # v_rtk
            2.0,   # theta_rtk
            0.2,   # y_lidar
            0.2,   # theta_lidar
            2,   # theta_vis
            0.5    # v_plc
        ]).astype(np.float32)
        # 初始状态估计 x0
        x0 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32).reshape(-1, 1)
        # 初始状态协方差 P
        P = np.diag([1.0, 1.0, 1.0, 1.0]).astype(np.float32)

        ### 创建并返回滤波器
        return KalmanFilter(F, H, Q, R, P, x0)
    

def get_rmc_info(lat, lon, ALGL_CONFIG: AlglGantryPositionConfig):
    """
        按经纬度计算UTM坐标
    """
    east, north, _, _ = utm.from_latlon(lat, lon)
    car_vector = np.array([east - ALGL_CONFIG.ORIGIN_EAST, north - ALGL_CONFIG.ORIGIN_NORTH])
    
    # 计算小车在前进轴上的投影（位置）
    gantry_positon = np.dot(car_vector, ALGL_CONFIG.FORWARD_UNIT)

    # 计算小车在垂直前进轴上的投影（位置）
    gantry_deviation = np.dot(car_vector, ALGL_CONFIG.CROSS_UNIT)
    
    return gantry_positon, gantry_deviation
    # 计算 x方向值与偏航角


# def find_lane(mask):
#     """
#         input: 二值图(mask)
#     """
#     histogram = np.sum(
#         mask[mask.shape[0] // 2 :, :], axis=0
#     )  # 取下半张图或者整张图 -- np.sum(mask[mask.shape[0] // 2 :, :], axis=0)
#     midpoint = int(histogram.shape[0] // 2)

#     leftx_base = np.argmax(histogram[:midpoint])
#     rightx_base = np.argmax(histogram[midpoint:]) + midpoint

#     # 设置向上（向前）滑动的窗口的尺寸

#     # 20 - 20
#     window_h = 10
#     window_w = 20  # 左右各 window_w ; 共2倍的window_w

#     # 设置minpix pre-window ;
#     minpix = 80 # 150

#     # Identify the x and y positions of all nonzero pixels in the image
#     nonzero = mask.nonzero()
#     nonzeroy = np.array(nonzero[0])
#     nonzerox = np.array(nonzero[1])

#     # Current positions to be updated later for each window in nwindows
#     # 左右两个车道的初始位置（window的初始横坐标）
#     leftx_current = leftx_base
#     rightx_current = rightx_base

#     # Create empty lists to receive left and right lane pixel indices
#     left_lane_inds = []
#     right_lane_inds = []

#     # move window left and right
#     n_window = int(histogram.shape[0] // window_h)  # 计算窗口的数量 --- 向下整除

#     count_l = 0
#     count_r = 0

#     result_left_x = []
#     result_left_y = []
#     result_right_x = []
#     result_right_y = []

#     for i in range(n_window):
#         #
#         win_y_low = mask.shape[0] - (i + 1) * window_h
#         win_y_high = mask.shape[0] - i * window_h
#         win_xleft_low = leftx_current - window_w
#         win_xleft_high = leftx_current + window_w
#         win_xright_low = rightx_current - window_w
#         win_xright_high = rightx_current + window_w

#         # Identify the nonzero pixels in x and y within the window #
#         good_left_inds = (
#             (nonzeroy >= win_y_low)
#             & (nonzeroy < win_y_high)
#             & (nonzerox >= win_xleft_low)
#             & (nonzerox < win_xleft_high)
#         ).nonzero()[0]
#         good_right_inds = (
#             (nonzeroy >= win_y_low)
#             & (nonzeroy < win_y_high)
#             & (nonzerox >= win_xright_low)
#             & (nonzerox < win_xright_high)
#         ).nonzero()[0]

#         left_lane_inds.append(good_left_inds)
#         right_lane_inds.append(good_right_inds)

#         # If you found > minpix pixels, recenter next window on their mean position
#         if len(good_left_inds) > minpix:
#             leftx_current = int(np.mean(nonzerox[good_left_inds]))
#         if len(good_right_inds) > minpix:
#             rightx_current = int(np.mean(nonzerox[good_right_inds]))

#         if len(good_left_inds) > 0:
#             count_l += 1

#         if len(good_right_inds) > 0:
#             count_r += 1

#     # Concatenate the arrays of indices (previously was a list of lists of pixels)
#     try:
#         left_lane_inds = np.concatenate(left_lane_inds)
#         right_lane_inds = np.concatenate(right_lane_inds)
#     except ValueError:
#         # Avoids an error if the above is not implemented fully
#         pass

#     # Extract left and right line pixel positions
#     leftx = nonzerox[left_lane_inds]
#     lefty = nonzeroy[left_lane_inds]
#     rightx = nonzerox[right_lane_inds]
#     righty = nonzeroy[right_lane_inds]

#     st = np.dstack((mask, mask, mask))
#     for t in range(len(lefty)):

#         cv2.circle(st, (leftx[t], lefty[t]), 2, (0, 255, 0), -1)
#     for y in range(len(righty)):
#         cv2.circle(st, (rightx[y], righty[y]), 2, (255, 0, 0), -1)


#     if count_l < 8:
#         slope_l = 0
#         intercepy_l = 0

#     if count_r < 8:
#         slope_r = 0
#         intercepy_r = 0

#     x = np.array(leftx)
#     y = np.array(mask.shape[0] - lefty)

#     # 使用 numpy.polyfit 函数进行线性拟合，1 表示线性
#     coefficients_l = np.polyfit(x, y, 1)

#     x2 = np.array(rightx)
#     y2 = np.array(mask.shape[0] - righty)
#     coefficients_r = np.polyfit(x2, y2, 1)

#     if count_l < 10:
#         coefficients_l = [0, 0]

#     if count_r < 10:
#         coefficients_r = [0, 0]

#     return coefficients_l, coefficients_r


# 离图像中心的偏移,暂时不用
# def compute_offset(k, b, image_width, image_height):
#     x_bottom = (image_height - b) / k if k != 0 else image_width / 2
#     center_x = image_width / 2
#     offset = x_bottom - center_x
#     return offset


def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("gantry_position_node")
    gantry_position_node = GantryPositionNode()
    
    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(gantry_position_node, freq=0.05, spin_interval=0)
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down gantry_position_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，gantry_position_node 正常退出")
    except Exception as e:
        logger.error(f"gantry_position_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁（exception_reporter会自动上报退出异常）
        try:
            gantry_position_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")
        
        if rclpy.ok():
            rclpy.shutdown()

                