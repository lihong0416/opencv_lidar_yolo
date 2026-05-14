from queue import Empty, Full
import traceback
from typing import Any
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from sympy import im
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rtg_common_package.base.camera_base import FrameStruct
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rclpy.publisher import Publisher
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter, AlgorithmServiceNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
import time
from multiprocessing import Queue, Process
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import numpy as np
from multiprocessing import Queue, Process
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum
from algorithms_package.algl_utils.config_util import get_algl_config
from rtg_algorithm_interfaces.msg import ExecStatusMsg, TruckDetectMsg, SideSafetyMsg, RecognizeResult, ImageData
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from algl_side_safety_package.workers.process_cabin_smash import SideTruckCabinSmashProcess
from algl_side_safety_package.workers.process_side_safe import SideSafeProcess
from rtg_common_package.lidar_utils import pc2_to_pcd, pc2_to_ndarray
from algl_side_safety_package.process_utils.points2img import Points2Img
from std_msgs.msg import Header
from collections import deque
import cv2

class SideSafeNode(AlgorithmServiceNodeWithExceptionReporter):
    def __init__(self, cabin_det_queue: Queue, cabin_res_queue: Queue, camlidar_det_queue: Queue, lock_res_queue: Queue):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(22))
        self.logger.info(f"Init SideSafeNode with device (name, id) list:\n{[(self.config.device_list[i].name, self.config.device_list[i].id ) for i in range(len(self.config.device_list))]}")
        
        # 车头检测结果队列 | 输入(img, cam_id, task) | 输出(40ft_cabin_left_state, 40ft_cabin_right_state, time)
        self.cabin_det_queue: Queue = cabin_det_queue 
        self.cabin_res_queue: Queue = cabin_res_queue
        self.camlidar_det_queue: Queue = camlidar_det_queue
        self.lock_res_queue: Queue = lock_res_queue

        self.cabin_smash_c14_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c15_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c16_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c17_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险

        self.button_lock_res_c14_res: dict | Any = None
        self.button_lock_res_c15_res: dict | Any = None
        self.button_lock_res_c16_res: dict | Any = None
        self.button_lock_res_c17_res: dict | Any = None

        self.plc_spreader_size: str | Any = None
        self.plc_hoist_height: float = 20.0
        self.plc_hoist_velocity: float = 0.0
        self.plc_trolley_pos: float = 5.0
        self.plc_spreader_landed: bool = False
        self.plc_spreader_locked: bool = False

        self.region_has_truck: bool = False
        self.truck_direction: str = "left" # left=左 right=右 none=未知 电气房侧面向动力房侧

        self.image_process = ImageProcess()
        self._init_exec_status_subscriber()
        self._init_truck_detect_subscriber()
        qos_profile_sensor_data.depth=1

        self.side_res_publisher: Publisher = self.create_publisher(
            msg_type=SideSafetyMsg,
            topic="/algl/SideSafetyMsg",
            qos_profile=qos_profile_sensor_data
        )

        # 锁钮参数生产者定时器（需要图片和点云融合数据）
        self.lock_button_producer_index = 0
        self.lock_button_producer_timer_group = MutuallyExclusiveCallbackGroup()
        self.lock_button_producer_timer = self.create_timer(
            timer_period_sec=0.1,
            callback=self._lock_button_producer_timer_callback,
            callback_group = self.lock_button_producer_timer_group
        )

        self.cam_cabin_res_checker = self.create_timer(0.04, self._timer_check_cabin_res)
        self.cam_cabin_res_checker = self.create_timer(0.04, self._timer_check_lock_res)
        
        self.pt2img_convter = Points2Img()
        self.point_queue_dict = {
            14: deque(maxlen=10),
            15: deque(maxlen=10),
            16: deque(maxlen=10),
            17: deque(maxlen=10),
        }
        self.device_data_dict = {
            14: {
                    "camera_id": 25,
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
                    "lidar_id": 6,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            15: {
                    "camera_id": 26,
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
                    "lidar_id": 7,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            16: {
                    "camera_id": 27,
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
                    "lidar_id": 8,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            17: {
                    "camera_id": 28,
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
                    "lidar_id": 9,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
        }
        self.point2img = None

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
        self.task_truck_type = msg.truck_type
        self.task_object_height = msg.object_height    

    def _init_truck_detect_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.truck_detect_subscriber = self.create_subscription(
            msg_type=TruckDetectMsg, 
            topic="/algl/TruckDetectMsg", 
            callback=self._truck_detect_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _truck_detect_callback(self, msg: TruckDetectMsg):
        self.region_has_truck = msg.region_has_truck
        self.truck_direction = msg.truck_direction.result

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None or frame.frame is None:
                return

            # 吊具低于10.5米且下降，或低于7.5米且不升高时，侧面判断危险区域是否有防砸
            task = "cabin_det"
            # if (self.plc_hoist_height < 10.5 and self.plc_hoist_velocity < 0.0) or \
            #     (self.plc_hoist_height < 7.5 and self.plc_hoist_velocity <= 0.0):
            # if self.plc_trolley_pos < 1.5:
            # img = self.image_process.rectify_frame(frame.frame, str(camera_id))
            img = frame.frame
            map_id2key = {25:14, 26:15, 27:16, 28:17}
            self.device_data_dict[map_id2key[camera_id]]["img"] = img
            self.device_data_dict[map_id2key[camera_id]]["is_effective"] = True

            # self.logger.info(f"cabin_det_input_queue= {self.cabin_det_queue.qsize()}")
            if self.plc_spreader_size is not None and self.plc_trolley_pos < 4.5:
                if self.cabin_det_queue.qsize() > 2:
                    self.cabin_det_queue.get(timeout=0.05)
                # TODO 最好要保证两个相机取的都是最近的图片
                self.cabin_det_queue.put((img, camera_id, self.plc_spreader_size, self.truck_direction), timeout=0.1)

            task = "lock_det"
            # 在车道侧视野范围内 / 吊具着箱或者闭锁 
            # if (self.plc_trolley_pos < 1.5) and (self.plc_hoist_height < 5.8) and \
            #     (self.plc_spreader_landed or self.plc_spreader_locked):
            #     pass 

            task = "anti_lift"



        except Empty:
            task = ""
        except:
            self.logger.error(traceback.format_exc())       

    def _plc_callback(self, msg: PlcMsg):
        try: 
            # self.plc_info = plc_utils.ros_to_zmq(msg)
            if msg is None:
                self.logger.warning("Received None PLC message")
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
        except Exception as e:
            self.logger.error(traceback.format_exc())

    def _rtk_callback(self, msg):
        pass

    def _imu_callback(self, msg: ImuMsg, id: int):
        pass
   
    def _lidar_callback(self, msg: PointCloud2, id: int):
        try:              
            points_array = pc2_to_ndarray(msg)
            map_id2key = {6:14, 7:15, 8:16, 9:17}
            self.point_queue_dict[map_id2key[id]].append(points_array)
            
            all_points = np.vstack([np.asarray(pcd) for pcd in self.point_queue_dict[map_id2key[id]]])
            self.device_data_dict[map_id2key[id]]["pts"] = all_points
            self.device_data_dict[map_id2key[id]]["is_effective"] = True

            # 40尺吊具，不需要用20尺那组相机做锁钮检测
            if self.plc_spreader_size is None or self.plc_spreader_size == SpreaderSizeEnum.SIZE_20.value:
                return

            # camera_id = self.device_data_dict[map_id2key[id]]["camera_id"]
            # region锁钮检测传图 在车道侧视野范围内 / 吊具着箱或者闭锁 
            # if self.plc_spreader_size is None or self.plc_spreader_size == SpreaderSizeEnum.SIZE_20.value:
            #     return
            
            # if (self.plc_trolley_pos < 1.5) and (self.plc_hoist_height < 5.8) and \
            #     (self.plc_spreader_landed or self.plc_spreader_locked):
            #     if self.camlidar_det_queue.qsize() > 2:
            #         self.camlidar_det_queue.get(timeout=0.05)
            #     self.camlidar_det_queue.put((map_id2key[id], camera_id, self.device_data_dict[map_id2key[id]]["img"], 
            #                             self.device_data_dict[map_id2key[id]]["pts"]), timeout=0.05)
            # end region

        except Empty:
            pass
        except Full:
            pass
        except:
            self.logger.error(traceback.format_exc()) 

    def _timer_check_cabin_res(self, ):
        try:
            if self.cabin_res_queue.qsize() == 0:
                return
            # int 25/26/27/28 - C14/C15/C16/C17 | int 0=无防砸风险/1=有防砸风险
            cam_id, cabin_smash_state = self.cabin_res_queue.get(timeout=0.1)
            map_cam2state = {25:self.cabin_smash_c14_state, 26:self.cabin_smash_c15_state, 27:self.cabin_smash_c16_state, 28:self.cabin_smash_c17_state} 
            match cam_id:
                case 25: self.cabin_smash_c14_state = cabin_smash_state
                case 26: self.cabin_smash_c15_state = cabin_smash_state
                case 27: self.cabin_smash_c16_state = cabin_smash_state
                case 28: self.cabin_smash_c17_state = cabin_smash_state

            map_cam2state[cam_id] = cabin_smash_state
            map_id2key = {25:14, 26:15, 27:16, 28:17}
            self._send_node_res(map_id2key[cam_id])
            if cabin_smash_state == 1:
                self.logger.info(f"cam={cam_id} - cabin_smash_state={map_cam2state[cam_id]}")
        except:
            self.logger.error(traceback.format_exc())

    def _timer_check_lock_res(self, ):
        try:
            if self.lock_res_queue.qsize() == 0:
                return
            (key_id, lock_res_item) = self.lock_res_queue.get(timeout=0.05)
            match key_id:
                case 14: self.button_lock_res_c14_res=lock_res_item
                case 15: self.button_lock_res_c15_res=lock_res_item
                case 16: self.button_lock_res_c16_res=lock_res_item
                case 17: self.button_lock_res_c17_res=lock_res_item               
            self._send_node_res(key_id)
        except Empty:
            return
        except:
            self.logger.error(traceback.format_exc())    

    def _send_node_res(self, key_id: int, ):
        msg = SideSafetyMsg()
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"SideSafeMsg_{key_id}"
        msg.header = msg_header
        match key_id:
            case 14: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c14_state
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case 15: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c15_state
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case 16: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c16_state 
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case 17: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c17_state   
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case _:  
                msg.anti_truck_canbin_smash = 0  
            
        msg.res_key = str(key_id)
        self.side_res_publisher.publish(msg)

    def _build_cntr_lock_result(self, key_id) -> RecognizeResult:
        # 创建图片数据列表，支持多相机
        image_data_list = []
        result = RecognizeResult()
        result.item = 'container_lock'
        match key_id:
            case 14: res_dict = self.button_lock_res_c14_res
            case 15: res_dict = self.button_lock_res_c15_res
            case 16: res_dict = self.button_lock_res_c16_res
            case 17: res_dict = self.button_lock_res_c17_res
            case _ : res_dict = None
        if res_dict is None:
            result.state = 0
            result.confident = 0.0
            result.result = "0"            
        else:
            # 如果有图片信息，添加到列表中
            if res_dict['images']['image']:
                image_data = ImageData()
                image_data.image = res_dict['images']['image']
                image_data.datetime = res_dict['images']['datetime']
                image_data_list.append(image_data)
            result.state = res_dict['state']
            result.confident = res_dict['confident']
            result.result = res_dict['result']
            result.images = image_data_list

        return result

    def _lock_button_producer_timer_callback(self):
        try: 
            # 1. 设备回调数据准备好才处理
            effective_device_keys = [key for key, data in self.device_data_dict.items() if data["is_effective"]]
            if len(effective_device_keys) == 0:
                return
            
            # 2. 吊具尺寸判断，此节点只处理40ft及以上尺寸
            if self.plc_spreader_size is None or self.plc_spreader_size == SpreaderSizeEnum.SIZE_20.value:
                return

            # 3. 只有内集卡才会装箱底锁钮（先用作业任务信息里的集卡类型 ExecStatusMsg.truck_type）
            # if self.task_truck_type != "ITK":
            #     return
            
            # 4. 快要抓到集装箱时进行，车道侧（起升高度<5.5m，小车位置<1.5m） | 吊具带箱（有着箱或者闭锁信号）
            if not ((self.plc_trolley_pos < 1.5) and (self.plc_hoist_height < 5.5) and \
                    (self.plc_spreader_landed or self.plc_spreader_locked)):
                return

            # 5. 轮询处理每个有效设备数据，每次最多处理两个设备，避免一次性处理所有设备数据导致阻塞过久
            max_handle_num = 1
            if len(effective_device_keys) > 1:
                max_handle_num = 2

            for _ in range(max_handle_num):
                try: 
                    device_key = effective_device_keys[self.lock_button_producer_index]
                    device_data = self.device_data_dict[device_key]

                    if self.camlidar_det_queue.qsize() > 2:
                        self.camlidar_det_queue.get_nowait()
                    self.camlidar_det_queue.put((device_key, device_data["camera_id"], device_data["img"], device_data["pts"]), timeout=0.01)
                finally:
                    self.lock_button_producer_index += 1
                    # 注意避免超出索引
                    if self.lock_button_producer_index >= len(effective_device_keys):
                        self.lock_button_producer_index = 0
        except Empty:
            pass
        except Full:
            pass
        except Exception as e:
            self.logger.error(traceback.format_exc())

def main(args=None):
    import multiprocessing
    multiprocessing.set_start_method('spawn')

    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("SideSafeNode")

    cabin_det_queue = multiprocessing.Queue(maxsize=4)
    cabin_res_queue = multiprocessing.Queue(maxsize=4)

    camlidar_det_queue = multiprocessing.Queue(maxsize=4)
    lock_res_queue = multiprocessing.Queue(maxsize=4)

    cabin_det_worker = SideTruckCabinSmashProcess(input_queue=cabin_det_queue, output_queue=cabin_res_queue,)
    cabin_det_worker.start()

    side_safe_woker = SideSafeProcess(input_queue=camlidar_det_queue, lock_res_queue=lock_res_queue)
    side_safe_woker.start()

    side_40ft_detect_node = SideSafeNode(cabin_det_queue=cabin_det_queue, cabin_res_queue=cabin_res_queue, camlidar_det_queue=camlidar_det_queue, lock_res_queue=lock_res_queue)

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(side_40ft_detect_node, freq=0.02, spin_interval=0)

    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"imu_anti_smash_node 异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            side_40ft_detect_node.destroy_node()

            cabin_det_queue.close()
            cabin_det_queue.cancel_join_thread()
            cabin_res_queue.close()
            cabin_res_queue.cancel_join_thread()

            camlidar_det_queue.close()
            camlidar_det_queue.cancel_join_thread()
            lock_res_queue.close()
            lock_res_queue.cancel_join_thread()

            if cabin_det_worker.is_alive():
                cabin_det_worker.join()
                cabin_det_worker.kill()
            if side_safe_woker.is_alive():
                side_safe_woker.join()
                side_safe_woker.kill()  
                
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")
        
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()