from algl_truck_ocr_package.data import DetectWorkerContext, TruckOCRInputData, TruckOCROutputData, WorkerType
from algorithms_package.configs.algl_config_base import AlglTruckOcrConfig
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao

from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import (TruckOcrMsg, ImageData, RecognizeResult, 
                                          GuidTask, GuidRes, TruckDetectMsg, ContainerPos)

from rtg_common_package import plc_utils
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg

import traceback
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from std_msgs.msg import Header
import time
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
from queue import Empty, Full
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from algl_person_detect_package.decorator.camera_frame_emulator import CameraFrameEmulator

@CameraFrameEmulator
class TruckOCRTestNode(AlgorithmServiceNodeWithExceptionReporter[AlglTruckOcrConfig]):
    def __init__(self, worker_contexts: list[DetectWorkerContext]):
        self.worker_contexts = worker_contexts
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        device_list = self.alg_dao.get_by_id(10)
        super().__init__(device_list)

        self.truck_ocr_publisher: Publisher = self.create_publisher(
            msg_type=TruckOcrMsg,
            topic="/algl/TruckOcrMsg",
            qos_profile=qos_profile_sensor_data
        )

        # 集卡引导任务，强制测试任务
        self.MC301 = GuidTask(
            in_guid=True, # 引导状态
            lane_id='00', # 车道号 
            pick_or_drop=2, # 抓放箱 1-pick 2-drop
            truck_id='JV1', # 
            ignore_truck=False,
            cntr_size=20,
            truck_pos='front', # front
            truck_type='ITK'
        )
        
        # 集卡引导任务和结果接收
        self._init_guid_task_subscriber()
        self._init_guid_res_subscriber()
        self._init_truck_detect_subscriber()

        # 集卡引导信息
        self.guid_state = 0 # 引导状态，0=未引导 1=引导中 2=引导到位 3=故障
        self.truck_distance = 0.0

        # 集卡检测信息 - 测试用写死数据
        self.has_truck = True  # 写死：有集卡
        self.truck_direction = "front"  # 写死：集卡方向
        self.truck_load_state = "100"  # 写死：集卡带箱状态 100=前20尺，用于触发 camera_id=23 的识别
        # 写死：容器位置信息，用于触发识别逻辑
        cntr_pos_1 = ContainerPos()
        cntr_pos_1.container_x = 2000.0  # 在 1000-2800 范围内，用于 camera_id=23 的进箱识别
        cntr_pos_1.container_fr = "front"
        cntr_pos_2 = ContainerPos()
        cntr_pos_2.container_x = 1900.0  # 在 1400-2400 范围内，用于 camera_id=24 的进箱识别
        cntr_pos_2.container_fr = "front"
        self.container_pos = [cntr_pos_1, cntr_pos_2]

        # plc信息 - 测试用写死数据（用于出箱识别）
        # 创建一个 PlcMsg 对象并转换为 PlcRtgStatus
        test_plc_msg = PlcMsg()
        test_plc_msg.hoist_height = 5.0  # < 7.0，满足出箱条件
        test_plc_msg.trolley_pos = 1.0  # < 2.0，满足出箱条件
        test_plc_msg.spreader_lock = True  # 满足出箱条件
        test_plc_msg.spreader_20f = True  # 20尺吊具，用于 camera_id=23
        test_plc_msg.spreader_40f = False
        test_plc_msg.spreader_45f = False
        # 使用 plc_utils 转换（会自动填充其他必需字段的默认值）
        self.plc_info = plc_utils.ros_to_zmq(test_plc_msg)

        self.timer = self.create_timer(
            timer_period_sec=0.1,
            callback=self._timer_callback
        )

        # 识别结果存储结构
        self.rec_res = {
            'container_fr':'',
            'container_code': {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': 0
                },
            },
            'container_iso': {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': 0
                },
            },
            'container_type': {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': 0
                },
            }
        }

    def refresh_rec_res(self, key):
        self.rec_res[key] = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }

    def get_context(self, camera_id: str, worker_type) -> DetectWorkerContext | None:
        """根据camera_id和worker_type获取对应的工作线程上下文"""
        for context in self.worker_contexts:
            if context.camera_id == camera_id and context.worker_type == worker_type:
                return context
        return None
    
    def put_cls_queue(self, input_data: TruckOCRInputData):
        """放入集卡箱类型检测队列"""
        camera_id = input_data.camera_id
        cls_context = self.get_context(str(camera_id), worker_type=WorkerType.TRUCK_CLS_WORKER)
        if cls_context is not None:
            try:
                cls_context.input_queue.put(input_data, timeout=0.01)
            except Full:
                self.logger.debug(f"Truck Detect Worker {camera_id} input queue full")

    def put_ocr_queue(self, input_data: TruckOCRInputData):
        """放入集卡OCR队列"""
        camera_id = input_data.camera_id
        ocr_context = self.get_context(str(camera_id), worker_type=WorkerType.TRUCK_OCR_WORKER)
        if ocr_context is not None:
            try:
                ocr_context.input_queue.put(input_data, timeout=0.01)
            except Full:
                self.logger.debug(f"Truck OCR Worker {camera_id} input queue full")

    def _init_guid_task_subscriber(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.guid_task_subscriber = self.create_subscription(
            msg_type=GuidTask, 
            topic="/algl/GuidTask", 
            callback=self._guid_task_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
    
    def _init_guid_res_subscriber(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.guid_res_subscriber = self.create_subscription(
            msg_type=GuidRes, 
            topic="/algl/GuidRes", 
            callback=self._guid_res_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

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

    def _guid_task_callback(self, msg:GuidTask):
        self.MC301 = self.MC301

    def _guid_res_callback(self, msg:GuidRes): 
        self.guid_state = msg.guid_state
        self.truck_distance = msg.truck_distance

    def _truck_detect_callback(self, msg: TruckDetectMsg):
        # self.has_truck = msg.has_truck
        # self.truck_direction = msg.truck_direction.result
        # self.truck_load_state = msg.truck_load_state.result
        # self.container_pos = list(msg.container_pos)
        # print(type(self.container_pos), self.container_pos)
        pass

    def _timer_callback(self):
        try:
            # 定时回调收取消息
            # FIXME 2025-11-09 由于相机回调和结果处理是定时触发的，需要考虑因频率差异导致数据覆盖问题
            # 在相机回调中根据 has_truck=False 重置结果
            # 但处理是异步的，异步结果可能会覆盖掉重置结果，所以这里再做一次has_truck的判断
            # 最后truck_id 在相机回调中记录的，因此这里也需要判断truck_id是否匹配，防止上一辆车的结果误更新
            for worker_context in self.worker_contexts:
                try:
                    output_data: TruckOCROutputData = worker_context.output_queue.get_nowait()         
                    truck_id = output_data.truck_id

                    # FIXME 2025-11-09 判断当前是否有集卡以及truck_id是否匹配，防止上一辆车的结果误更新
                    if self.has_truck and truck_id==self.MC301.truck_id:
                        for res_item in output_data.result_list:
                            print("time:",time.time(),"res_item:", res_item)
                            key = res_item.key
                            self.rec_res[key] = res_item.value
                except:
                    continue
            
            # # 目前无论是否有识别结果都定时发送消息，频率10Hz
            self.send_msg()

        except Empty:
            self.logger.warning("res empty".format(traceback.format_exc()))    
        except:
            self.logger.warning("{}".format(traceback.format_exc()))   
        
    def send_msg(self):
        msg = TruckOcrMsg()
        # print(self.rec_res)
        fields = [
            'container_code',
            'container_iso',
            'container_type',
        ]

        for field in fields:
            result = self._build_recognize_result(field)
            setattr(msg, field, result)
        msg.container_fr = self.rec_res['container_fr']
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"truck_ocr_frame_{id}"
        msg.header = msg_header
        
        # 测试模式：注释掉实际发布，但记录日志确认走到了这里
        self.logger.info(f"  - container_code: state={msg.container_code.state}, result='{msg.container_code.result}', confident={msg.container_code.confident}")
        self.logger.info(f"  - container_iso: state={msg.container_iso.state}, result='{msg.container_iso.result}', confident={msg.container_iso.confident}")
        self.logger.info(f"  - container_type: state={msg.container_type.state}, result='{msg.container_type.result}', confident={msg.container_type.confident}")
        self.logger.info(f"  - container_fr: '{msg.container_fr}'")
        
        # 正式发布消息（测试时取消注释以正式发送）
        # self.truck_ocr_publisher.publish(msg)

    def _build_recognize_result(self, key: str) -> RecognizeResult:
        image_data = ImageData()
        image_data.image = self.rec_res[key]['images']['image']
        image_data.datetime = self.rec_res[key]['images']['datetime']
        result = RecognizeResult()
        result.item = key
        result.state = self.rec_res[key]['state']
        result.confident = self.rec_res[key]['confident']
        result.result = self.rec_res[key]['result']
        result.images = [image_data]
        return result

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            
            if frame is None:
                return
            img = frame.frame
            
            # FIXME 2025-11-09 判断当前是否有集卡，是否增加判断truck_id是否匹配
            if self.has_truck: 
                truck_id = self.MC301.truck_id
                # region 特殊箱分类
                if camera_id == 38:
                    # if self.truck_load_state in ["100", "001", "010", "101", "111", "121"]: # 如果集卡带箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺 101=双箱
                    # TODO 频率非常快，考虑优化
                    for cntr_pos in self.container_pos:
                        self.put_cls_queue(TruckOCRInputData(
                            camera_id=str(camera_id),
                            image=img,
                            truck_id=truck_id,
                            container_x=cntr_pos.container_x,
                            container_fr=cntr_pos.container_fr,
                            capture_time=time.time()
                        ))
                # endregion
                
                # region 侧面箱号识别
                if camera_id in [23, 24]:
                    if self.truck_load_state in ["100", "001", "010", "101"]: # 如果集卡带箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺 101=双箱
                        if camera_id == 23:
                            for cntr_pos in self.container_pos:
                                if 1000 < cntr_pos.container_x <2800:
                                    self.logger.info("进箱 20 尺识别")
                                    self.put_ocr_queue(TruckOCRInputData(
                                        camera_id=str(camera_id),
                                        image=img,
                                        truck_id=truck_id,
                                        container_x=cntr_pos.container_x,
                                        container_fr=cntr_pos.container_fr,
                                        capture_time=time.time()
                                    ))             
                    elif self.truck_load_state in ["111", "121"]:
                        if camera_id == 24:
                            for cntr_pos in self.container_pos:
                                if 1400 < cntr_pos.container_x < 2400:
                                    self.logger.info("进箱 40/45 尺识别")
                                    self.put_ocr_queue(TruckOCRInputData(
                                        camera_id=str(camera_id),
                                        image=img,
                                        truck_id=truck_id,
                                        container_x=cntr_pos.container_x,
                                        container_fr=cntr_pos.container_fr,
                                        capture_time=time.time()
                                    ))
                    
                    if self.plc_info is not None:
                        # 吊具在车道侧且带箱
                        if  (self.plc_info.hoist_height < 7.0 and \
                            self.plc_info.trolley_pos  < 2.0 and \
                            self.plc_info.spreader_lock == True):
                            # 20尺吊具 - C12
                            if self.plc_info.spreader_20f == True and camera_id==23:
                                self.logger.info("出箱 20尺 识别触发")
                                for cntr_pos in self.container_pos:
                                    self.put_ocr_queue(TruckOCRInputData(
                                        camera_id=str(camera_id),
                                        image=img,
                                        truck_id=truck_id,
                                        container_x=cntr_pos.container_x,
                                        container_fr=cntr_pos.container_fr,
                                        capture_time=time.time()
                                    ))
                            # 40/45尺吊具 - C13
                            if (self.plc_info.spreader_40f == True or self.plc_info.spreader_45f == True ) and camera_id==24:
                                self.logger.info("出箱 40/45尺 识别触发")
                                for cntr_pos in self.container_pos:
                                    self.put_ocr_queue(TruckOCRInputData(
                                        camera_id=str(camera_id),
                                        image=img,
                                        truck_id=truck_id,
                                        container_x=cntr_pos.container_x,
                                        container_fr=cntr_pos.container_fr,
                                        capture_time=time.time()
                                    ))
                # endregion
            else:
                items = ['container_code', 'container_iso', 'container_type']
                for item in items:
                    # 没车的时候刷新结果
                    self.refresh_rec_res(item)
        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {traceback.format_exc()}")

    def _camera_callback(self, msg: CameraMsg):
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        pass
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        pass
    
    def _plc_callback(self, msg: PlcMsg):
        '''
            img_gantry_deviation/gantry_angle
        '''
        # self.plc_info = plc_utils.ros_to_zmq(msg)
        pass
        
    def _sync_callback(self, *msgs):
        pass
    
    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError
    
    def _laser_callback(self, msg):
        raise NotImplementedError