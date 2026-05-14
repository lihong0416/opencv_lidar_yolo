from queue import Empty, Full
import traceback
from typing import Any
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rtg_common_package.base.camera_base import FrameStruct
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter, AlgorithmServiceNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from rtg_algorithm_interfaces.msg import ExecStatusMsg, AntiSmashMsg, TruckLandPos
from algl_side_safety_package.process_utils.imu_data_utils import ImuSampleData, current_signal_status, inormal_detection, save_debug_fig, save_debug_data
from algl_side_safety_package.workers.process_board_smash import BoardSmashProcess
import time
from multiprocessing import Queue, Process
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import numpy as np
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum, ActionTypeEnum, PositionTypeEnum
from algorithms_package.algl_utils.config_util import get_algl_config

class BoardSmashDetNode(AlgorithmServiceNodeWithExceptionReporter):
    def __init__(self, c22_smash_img_q: Queue, c22_smash_res_q: Queue):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(20))
        self.logger.info(f"Init ImuAntiSmashNode with device (name, id) list:\n{[(self.config.device_list[i].name, self.config.device_list[i].id ) for i in range(len(self.config.device_list))]}")

        self.c22_smash_img_q = c22_smash_img_q
        self.c22_smash_res_q = c22_smash_res_q

        self.imu_board_smash_state: int = 0 # imu判断防压
        self.cam_board_smash_state: int = 0 # 视觉判断防压
        self.pos_board_smash_state: int = 0 # 位置判断防压
        self.send_board_smash_state: int = 0 # 上一次发送的结果

        self.plc_info: PlcRtgStatus | Any = None
        self.plc_hoist_height: float | Any = None
        self.plc_hoist_velocity: float | Any = None
        self.plc_trolley_pos: float | Any = None
        self.plc_spreader_locked: bool | Any = None
        self.plc_spreader_landed: bool | Any = None
        self.plc_spreader_size: str | Any = None

        self.task_object_height: float | Any = 2.9
        self.task_truck_type: str | Any = "ITK"
        self.task_action_type: int | Any = None  # 动作类型，用于判断是否为放箱作业
        self.task_position_type: int | Any = None  # 位置类型，用于判断是否为车道侧

        self.truck_trolley_pos: float = 0.45
        self.truck_gantry_pos: float = 0.0

        self.imu_roll_deg: float | Any = None
        self.imu_pitch_deg: float | Any = None
        self.imu_yaw_deg: float | Any = None

        self.imu_sample_data = ImuSampleData() 
        self.image_process = ImageProcess()

        self.imu_sampler = self.create_timer(0.02, self._timer_imu_sample)
        self.imu_checker = self.create_timer(0.5, self._timer_imu_check)
        self.pos_checker = self.create_timer(0.1, self._timer_pos_check)
        self.cam_res_checker = self.create_timer(0.04, self._get_cam_res)

        # self.timer_save = self.create_timer(5.0, self._timer_imu_save)
        
        self._init_exec_status_subscriber()
        self._init_truck_land_subscriber()

        qos_profile_sensor_data.depth=1
        self.anti_smash_publisher: Publisher = self.create_publisher(
            msg_type=AntiSmashMsg,
            topic="/algl/AntiSmashMsg",
            qos_profile=qos_profile_sensor_data
        )
        self._refresh_state()
        
    def _init_exec_status_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.exec_status_subscriber = self.create_subscription(
            msg_type=ExecStatusMsg, 
            topic="/rtg/task_exec_status", 
            callback=self._exec_status_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _exec_status_callback(self, msg: ExecStatusMsg):
        if msg is None:
            self.logger.warning(f"recv none ExecStatusMsg {str(msg)}")
            return
        self.task_truck_type = msg.truck_type
        self.task_object_height = msg.object_height
        self.task_action_type = msg.action_type  # 保存动作类型，用于判断是否为放箱作业
        self.task_position_type = msg.position_type  # 保存位置类型，用于判断是否为车道侧

    def _init_truck_land_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.exec_status_subscriber = self.create_subscription(
            msg_type=TruckLandPos, 
            topic="/algl/TruckLandPos", 
            callback=self._truck_land_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _truck_land_callback(self, msg: TruckLandPos):
        if msg.land_y != 9999.0: #  9999.0 为未识别数值
            self.truck_gantry_pos = msg.land_y 
        else:
            self.truck_gantry_pos = 0.0
        self.truck_trolley_pos = msg.land_x

    def _should_skip_safety_report(self) -> bool:
        """
        判断是否应该跳过安全上报
        
        当着箱信号为True时，应该跳过不安全上报（表示已经着箱）
        注意：正常没有着箱的情况下，闭锁状态是需要检测的（吊具带箱下降需要防压检测）
        
        Returns:
            True: 应该跳过安全上报（已着箱）
            False: 正常进行安全检测
        """
        if self.plc_spreader_landed:
            return True
        if not self.plc_spreader_locked:
            return True
        return False
        
    def _check_detect_board_smash(self, ):
        '''
            车道侧放箱任务 + 小车位置 + 起升位置 + 起升速度方向的组合判断
            - action_type == 3 (放箱任务)
            - position_type == 2 (车道侧)
            - 小车位置 < 2.5 (在车道侧)
            - 起升高度 < 10.5 (安全高度以下)
            - 起升速度 <= 0 (非起升往上)
        '''
        # 测试用
        # self.task_action_type = 3
        # self.task_position_type = 2

        try:
            # 检查是否为车道侧放箱任务
            if self.task_action_type is None or self.task_action_type != ActionTypeEnum.LAND.value:
                # print(self.task_action_type)
                # print('self.task_action_type')
                return False
            if self.task_position_type is None or self.task_position_type != PositionTypeEnum.CT.value:
                # print(self.task_position_type)
                # print('self.task_position_type')
                return False
            
            # 检查小车位置（车道侧）
            if self.plc_trolley_pos is None or self.plc_trolley_pos >= 2.5:
                return False
            
            # 检查起升高度（安全高度以下）
            if self.plc_hoist_height is None or self.plc_hoist_height >= 10.5:
                return False
            
            # 检查起升速度（非起升往上）
            if self.plc_hoist_velocity is None or self.plc_hoist_velocity > 0.0:
                return False
            
            # 检查吊具是否带箱
            if self.plc_spreader_locked is None or self.plc_spreader_locked == False:
                return False
            
            return True
        except:
            self.logger.error(traceback.format_exc())
            return False

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            # self.logger.info(f"{camera_id} - recv frame")
            if camera_id == 38 and frame is not None and frame.frame is not None:
                if self._check_detect_board_smash():
                    img = self.image_process.rectify_frame(frame.frame, str(camera_id))
                    if self.c22_smash_img_q.qsize() > 2:
                        self.c22_smash_img_q.get(timeout=0.1)
                    # (img, cntr_type, spreader_h, is_tall)
                    self.task_object_height = round(self.task_object_height, 2)
                    is_tall = True if self.task_object_height == 2.9 else False
                    # # 测试用
                    # is_tall = False
                    # print(self.task_object_height)
                    print(f'is_tall: {is_tall}')
                    self.c22_smash_img_q.put((img, self.plc_spreader_size, self.plc_hoist_height, self.plc_trolley_pos, is_tall), timeout=0.1)
                else: # 非判断区域复位
                    self.cam_board_smash_state = 0
        except Empty:
            task = "board_smash_detect"
            self.c22_smash_img_q.put((img, str(camera_id), task), timeout=0.1)
        except:
            self.logger.error(traceback.format_exc())       

    def _imu_callback(self, msg: ImuMsg, id: int):
        # print('imu', msg)
        if msg is None:
            self.logger.warning("Received None IMU message")
            return
        self.imu_roll_deg = msg.roll_deg
        self.imu_pitch_deg = msg.pitch_deg
        self.imu_yaw_deg = msg.yaw_deg

    def _plc_callback(self, msg: PlcMsg):
        # self.plc_info = plc_utils.ros_to_zmq(msg)
        # print('plc', msg)
        if msg is None:
            self.logger.warning("Received None IMU message")
            return
        self.plc_hoist_height = msg.hoist_height
        self.plc_hoist_velocity = msg.hoist_velocity 
        self.plc_trolley_pos = msg.trolley_pos
        self.plc_spreader_landed = msg.spreader_landed
        self.plc_spreader_locked = msg.spreader_lock

        if msg.spreader_20f:
            self.plc_spreader_size = SpreaderSizeEnum.SIZE_20.value
        elif msg.spreader_40f:
            self.plc_spreader_size = SpreaderSizeEnum.SIZE_40.value
        elif msg.spreader_45f:
            self.plc_spreader_size = SpreaderSizeEnum.SIZE_45.value

    def _rtk_callback(self, msg):
        pass
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        pass

    def _timer_imu_sample(self, ):
        """
            定时0.02采样数据
        """
        # 车道侧起升开始下降
        # if self.plc_trolley_pos < 1.0 and self.plc_hoist_height < 20.0:
            # self.logger.info(f"{self.imu_pitch_deg}, {self.imu_roll_deg}")
        if (self.imu_pitch_deg is not None) and (self.imu_roll_deg is not None) \
            and (self.plc_hoist_height is not None):
            self.imu_sample_data.update(time_stamp=time.time(), 
                                        pitch_deg=self.imu_pitch_deg, 
                                        roll_deg=self.imu_roll_deg,
                                        hoist_height=self.plc_hoist_height)
        # else:
        #     self.imu_sample_data.refresh()

        # # 找箱后刷新数据
        if self.plc_spreader_landed:
            self.imu_sample_data.refresh()
        
    def _timer_imu_check(self, ):
        """
            定时0.5检查数据imu采样数据
        """
        if len(self.imu_sample_data.time_stamps) < 750:
            return
        
        # 着箱状态判断：已着箱时跳过检测
        if self._should_skip_safety_report():
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        # 检查是否为车道侧放箱任务
        is_landing_to_ct = (self.task_action_type is not None and self.task_action_type == ActionTypeEnum.LAND.value and
                           self.task_position_type is not None and self.task_position_type == PositionTypeEnum.CT.value)
        
        # 起升往上时不检测（防止抓箱后上升误报）
        if self.plc_hoist_velocity is not None and self.plc_hoist_velocity > 0.0:
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        # 只有车道侧放箱任务时才检测
        if not is_landing_to_ct:
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        # 检查位置和高度条件
        if (self.plc_trolley_pos is None or self.plc_trolley_pos >= 2.5 or
            self.plc_hoist_height is None or self.plc_hoist_height >= 10.5):
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        tik = time.time()
        pitch_signal = np.array(self.imu_sample_data.pitch_degs)
        roll_signal = np.array(self.imu_sample_data.roll_degs)
        time_stamps = np.array(self.imu_sample_data.time_stamps)
        hoist_heights = np.array(self.imu_sample_data.hoist_height)
        
        # if self.ALGL_CONFIG.DEBUG
        # save_debug_fig(time_stamps, pitch_signal, roll_signal, hoist_heights)             
        # save_debug_data(time_stamps, pitch_signal, roll_signal, hoist_heights) 
        # cntr_smash 与集装箱碰撞 车道侧 / 起升
        # board_smash 与车板前后前后导板碰撞 
        # normal_smash 与
        check_mode = "normal_smash"

        if self.plc_hoist_height is not None and self.plc_trolley_pos is not None:
            if (4.7 < self.plc_hoist_height < 7.5) and (self.plc_trolley_pos < 1.0):
                check_mode = "cntr_smash" 
            if (self.plc_hoist_height < 4.7) and (self.plc_hoist_velocity < 0.0): # 地处起升往下
                check_mode = "board_smash"

        pitch_period_fft, pitch_main_amplitude, pitch_mean_val, \
            roll_period_fft, roll_main_amplitude, roll_mean_val = current_signal_status(pitch_signal, roll_signal, time_stamps,)

        pitch_value, roll_value = self.imu_pitch_deg, self.imu_roll_deg

        if inormal_detection(pitch_value, roll_value, pitch_main_amplitude, pitch_mean_val, roll_main_amplitude, roll_mean_val, check_mode):
            self.imu_board_smash_state = 1
            # self.logger.warning("imu 检测到防压异常, pitch_value:{}, roll_value{}, pitch_main_amplitude:{}, pitch_mean_val:{}, roll_main_amplitude:{}, roll_mean_val:{}".format(pitch_value, roll_value, pitch_main_amplitude, pitch_mean_val, roll_main_amplitude, roll_mean_val, check_mode))
        else:
            self.imu_board_smash_state = 0
        # 强制
        self.imu_board_smash_state = 0
        self._refresh_state()
        # self.logger.info(f"imu_anti_smash_check 检测耗时: {time.time()-tik:.4f} 秒, pitch_main_amplitude={pitch_main_amplitude}, roll_main_amplitude={roll_main_amplitude}   ")

    def _timer_imu_save(self, ):
        pass

    def _timer_pos_check(self, ):
        # 着箱状态判断：已着箱时跳过检测
        if self._should_skip_safety_report():
            self.pos_board_smash_state = 0
            self._refresh_state()
            return
        
        # 检查是否为车道侧放箱任务
        is_landing_to_ct = (self.task_action_type is not None and self.task_action_type == ActionTypeEnum.LAND.value and
                           self.task_position_type is not None and self.task_position_type == PositionTypeEnum.CT.value)
        
        if (self.plc_trolley_pos is not None) and (self.plc_hoist_height is not None) and (self.plc_hoist_velocity is not None ):
            # 车道侧放箱任务 + 小车位置 < 2.5 + 起升高度 < 10.5 + 起升速度 <= 0
            if is_landing_to_ct and (self.plc_trolley_pos < 2.5) and (self.plc_hoist_height < 10.5) and self.plc_hoist_velocity <= 0.0:
                if abs(self.truck_gantry_pos) > 0.25:
                    self.pos_board_smash_state = 1
                    self.logger.warning(f"truck_gantry_pos={self.truck_gantry_pos}  check board_smash_state={self.pos_board_smash_state}")
                # TODO 并行条件
                elif abs(self.truck_trolley_pos - self.plc_trolley_pos) > 0.3 and (self.plc_hoist_height < 5.5):
                    self.pos_board_smash_state = 1
                    self.logger.warning(f"truck_trolley_pos={self.truck_trolley_pos}|plc_trolley_pos={self.plc_trolley_pos} check board_smash_state={self.pos_board_smash_state}")
                else:
                    self.pos_board_smash_state = 0
                # note 强制位置判断状态
                # self.pos_board_smash_state = 0
            else: # 不满足故障判断条件强制复位
                self.pos_board_smash_state = 0
        else:
            self.pos_board_smash_state = 0
        self._refresh_state()
        
    def _get_cam_res(self, ):
        if self.c22_smash_res_q.qsize() == 0:
            return
        
        is_safe = self.c22_smash_res_q.get(timeout=0.1)
        
        # 着箱状态判断：已着箱时跳过检测
        if self._should_skip_safety_report():
            self.cam_board_smash_state = 0
            self._refresh_state()
            return
        
        if is_safe:
            self.cam_board_smash_state = 0
        else:
            self.cam_board_smash_state = 1
            # self.logger.warning(f"camera 检测到防压异常 {is_safe}")

        self._refresh_state()

    def _refresh_state(self, state=0):
        anti_truck_board_smash = 0
        # 测试用
        # self.pos_board_smash_state = 0   # 调试时位置判断强制为安全
        if (self.cam_board_smash_state!=0) or (self.imu_board_smash_state!=0) or (self.pos_board_smash_state!=0):
            anti_truck_board_smash = 1

        if self.send_board_smash_state != anti_truck_board_smash:
            self.logger.warning(f"发送防压导板状态: {state}, cam_board_smash_state={self.cam_board_smash_state}, imu_board_smash_state={self.imu_board_smash_state}, pos_board_smash_state={self.pos_board_smash_state}")

        self.anti_truck_board_smash = anti_truck_board_smash
        
        msg = AntiSmashMsg()
        msg.anti_truck_board_smash = self.anti_truck_board_smash
        msg.anti_truck_container_smash = 0
        self.anti_smash_publisher.publish(msg)

        # self.logger.info(f"发送防压导板状态: {state}")


def main(args=None):
    import multiprocessing
    multiprocessing.set_start_method('spawn')

    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("BoardSmashDetNode")
    smash_img_queue = multiprocessing.Queue(maxsize=3)
    smash_res_queue = multiprocessing.Queue(maxsize=3)

    _ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
    _worker = BoardSmashProcess(input_queue=smash_img_queue, output_queue=smash_res_queue)
    _worker.start()

    imu_anti_smash_node = BoardSmashDetNode(c22_smash_img_q=smash_img_queue, c22_smash_res_q=smash_res_queue)

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(imu_anti_smash_node, freq=0.02, spin_interval=0)

    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"imu_anti_smash_node 异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            imu_anti_smash_node.destroy_node()

            smash_img_queue.close()
            smash_img_queue.cancel_join_thread()
            smash_res_queue.close()
            smash_res_queue.cancel_join_thread()
            if _worker.is_alive():
                _worker.join()
                _worker.kill()
                
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()