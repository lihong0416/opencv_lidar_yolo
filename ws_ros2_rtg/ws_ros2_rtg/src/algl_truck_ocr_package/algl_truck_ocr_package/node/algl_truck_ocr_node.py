import copy

from algl_truck_ocr_package.data import DetectWorkerContext, TruckOCRInputData, TruckOCROutputData, WorkerType
from algorithms_package.configs.algl_config_base import AlglTruckOcrConfig
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao

from algl_truck_detect_package.data_objects import TruckAlglResult, TruckLoadState
from algl_truck_ocr_package.data import ContainerRecRes
from rclpy.timer import Timer
from rtg_algorithm_interfaces.msg import (
    ContainerPos,
    TruckOcrMsg,
    ImageData,
    RecognizeResult,
    GuidTask,
    GuidRes,
    TruckDetectMsg,
    TaskInfoMsg
)

from sensor_device_interfaces.msg._plc_msg import PlcMsg

import traceback
from rclpy.publisher import Publisher
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from std_msgs.msg import Header
import time
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
from queue import Empty, Full
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup


class TruckOCRNode(AlgorithmServiceNodeWithExceptionReporter[AlglTruckOcrConfig]):
    def __init__(self, worker_contexts: list[DetectWorkerContext]):
        self.worker_contexts = worker_contexts
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(10))

        self.truck_ocr_publisher: Publisher = self.create_publisher(
            msg_type=TruckOcrMsg, topic="/algl/TruckOcrMsg", qos_profile=qos_profile_sensor_data
        )

        self.target_rec_res: ContainerRecRes = ContainerRecRes()
        self.rec_res: ContainerRecRes = ContainerRecRes()

        self.guid_task: GuidTask | None = None
        self.task_info: TaskInfoMsg | None = None
        # 集卡引导任务，强制测试任务
        # self.guid_task = GuidTask(
        #     in_guid=True, # 引导状态
        #     lane_id='00', # 车道号
        #     pick_or_drop=2, # 抓放箱 1-pick 2-drop
        #     truck_id='none', #
        #     ignore_truck=False,
        #     cntr_size=20,
        #     truck_pos='front', # front
        #     truck_type='ITK'
        # )

        # 集卡引导任务和任务信息接收
        self._init_truck_detect_subscriber()
        self._init_task_info_subscriber()

        # 集卡引导信息
        self.guid_state: int = 0  # 引导状态，0=未引导 1=引导中 2=引导到位 3=故障
        self.truck_distance: float = 0.0

        # 集卡检测信息
        self.region_has_truck: bool = False
        self.truck_load_state: str = "none"
        self.container_pos: list[ContainerPos] = []

        # plc信息
        self.plc_info: PlcMsg | None = None
        self.pre_lock_state = False

        self.send_state: bool = False
        self.last_spreader_lock_state: bool | None = None
        self.send_rec_res: ContainerRecRes = ContainerRecRes()

        self.timer: Timer = self.create_timer(
            timer_period_sec=0.1, callback=self._timer_callback, callback_group=MutuallyExclusiveCallbackGroup()
        )

    def get_context(self, camera_id: str, worker_type) -> DetectWorkerContext | None:
        """根据camera_id和worker_type获取对应的工作线程上下文"""
        for context in self.worker_contexts:
            if context.camera_id == camera_id and context.worker_type == worker_type:
                return context
        return None

    def put_ctx_queue(self, input_data: TruckOCRInputData, worker_type: WorkerType):
        """放入检测队列"""
        camera_id = input_data.camera_id
        context = self.get_context(str(camera_id), worker_type=worker_type)
        if context is not None:
            try:
                context.input_queue.put(input_data, timeout=0.01)
            except Full:
                self.logger.debug(f"Truck Detect Worker {camera_id} input queue full")

    def _init_task_info_subscriber(self):
        self.guid_task_subscriber = self.create_subscription(
            msg_type=TaskInfoMsg,
            topic="/algl/TaskInfoMsg",
            callback=self._task_info_callback,
            qos_profile=10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def _init_truck_detect_subscriber(
        self,
    ):
        qos_profile_sensor_data.depth = 1
        self.truck_detect_subscriber = self.create_subscription(
            msg_type=TruckDetectMsg,
            topic="/algl/TruckDetectMsg",
            callback=self._truck_detect_callback,
            qos_profile=qos_profile_sensor_data,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def _task_info_callback(self, msg: TaskInfoMsg):
        if msg.task_id:
            self.task_info = msg
            self.logger.info(f"recv task info: {msg}")
        else:
            self.task_info = None
            self.logger.info(f"stop task: {msg}")

    def _truck_detect_callback(self, msg: TruckDetectMsg):
        self.region_has_truck = msg.region_has_truck
        self.truck_load_state = msg.truck_load_state.result
        self.container_pos = list(msg.container_pos)

    def _timer_callback(self):
        try:
            # 定时回调收取消息
            # FIXME 2025-11-09 由于相机回调和结果处理是定时触发的，需要考虑因频率差异导致数据覆盖问题
            # 在相机回调中根据 has_truck=False 重置结果
            # 但处理是异步的，异步结果可能会覆盖掉重置结果，所以这里再做一次has_truck的判断
            # 最后truck_id 在相机回调中记录的，因此这里也需要判断truck_id是否匹配，防止上一辆车的结果误更新

            region_has_truck = self.region_has_truck
            container_id: str = self._get_container_id()

            if (not container_id) or (not region_has_truck):
                self.target_rec_res = ContainerRecRes()
                self.rec_res = ContainerRecRes()
                self.send_state = False # 任务结束后(TaskInfo会收到一个container_id为空的信号)，发送状态做一次更新
                self.send_rec_res = ContainerRecRes()

            for worker_context in self.worker_contexts:
                try:
                    output_data: TruckOCROutputData = worker_context.output_queue.get_nowait()
                    if region_has_truck:
                        if output_data.container_fr:
                            self.rec_res.container_fr = output_data.container_fr
                        for res_item in output_data.result_list:
                            # print("time:", time.time(), "res_item:", res_item)
                            key = res_item.key
                            value = res_item.value
                            if value.result and value.result != "none":
                                self.rec_res.result_dict[key] = value
                except:
                    continue

            if container_id and container_id == self.target_rec_res.result_dict["container_code"].result:
                self.rec_res = copy.deepcopy(self.target_rec_res)
                if not self.send_state:
                    self.send_rec_res = copy.deepcopy(self.rec_res)
                    self.send_state = True
            elif container_id and container_id == self.rec_res.result_dict["container_code"].result:
                self.target_rec_res = copy.deepcopy(self.rec_res)
                if not self.send_state:
                    self.send_rec_res = copy.deepcopy(self.rec_res)
                    self.send_state = True
            # 出箱识别不一致上报的场景
            elif self.plc_info is not None and ((self.plc_info.hoist_height <= 4.3 or self.plc_info.spreader_landed is True) and self.plc_info.trolley_pos < 2.0):
                if not self.send_state:
                    self.send_rec_res = copy.deepcopy(self.rec_res)
                    self.send_state = True
            # 吊具开锁在车道侧下放(进箱识别不一致上报的场景)
            elif self.plc_info is not None and (self.plc_info.spreader_lock is False and self.plc_info.trolley_pos < 2.0 and self.plc_info.hoist_velocity < 0 and self.plc_info.hoist_height <= 20.0):
                if not self.send_state:
                    self.send_rec_res = copy.deepcopy(self.rec_res)
                    self.send_state = True
            # 目前无论是否有识别结果都定时发送消息，频率10Hz
            self.send_msg(self.send_rec_res)

            if self.send_rec_res.result_dict['container_code'].result != 'none' and self.send_rec_res.result_dict['container_code'].result != '':
                self.logger.info(f"send_rec_res: {self.send_rec_res}")

            # 发送状态更新：如果开闭锁发生变化就更新
            if self.plc_info is not None:
                if self.last_spreader_lock_state != self.plc_info.spreader_lock:
                    self.send_state = False
                self.last_spreader_lock_state = self.plc_info.spreader_lock

        except Empty:
            self.logger.warning("res empty".format(traceback.format_exc()))
        except:
            self.logger.warning("{}".format(traceback.format_exc()))

    def send_msg(self, rec_res: ContainerRecRes):
        msg = TruckOcrMsg()
        fields = [
            "container_code",
            "container_iso",
            "container_type",
        ]

        for field in fields:
            result = self._build_recognize_result(field, rec_res.result_dict)
            setattr(msg, field, result)
        msg.container_fr = rec_res.container_fr
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"truck_ocr_frame_{id}"
        msg.header = msg_header
        self.truck_ocr_publisher.publish(msg)

    def _build_recognize_result(self, key: str, rec_res: dict[str, TruckAlglResult]) -> RecognizeResult:
        image_data = ImageData()
        image_data.image = rec_res[key].image.image_path
        image_data.datetime = rec_res[key].image.datetime
        result = RecognizeResult()
        result.item = key
        result.state = rec_res[key].state
        result.confident = rec_res[key].confident
        result.result = rec_res[key].result
        result.images = [image_data]
        return result

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            plc_info = self.plc_info
            if frame is None or plc_info is None:
                return

            container_id = self._get_container_id()
            if not self.region_has_truck:
                self._input_empty(camera_id, container_id)
                return

            img = frame.frame

            container_pos = self.container_pos
            truck_load_state = self.truck_load_state

            # 优先判断吊具是否在工作区域并且带箱
            if plc_info.hoist_height < 5.0 and plc_info.trolley_pos < 2.0 and plc_info.spreader_lock == True:
                if camera_id == 38:
                    for cntr_pos in container_pos:
                        self.put_ctx_queue(
                            TruckOCRInputData(
                                camera_id=str(camera_id),
                                image=img,
                                container_id=container_id,
                                container_fr=cntr_pos.container_fr,
                            ),
                            worker_type=WorkerType.TRUCK_CLS_WORKER,
                        )
                elif camera_id == 23 and plc_info.spreader_20f:
                    for cntr_pos in self.container_pos:
                        self.put_ctx_queue(
                            TruckOCRInputData(
                                camera_id=str(camera_id),
                                image=img,
                                container_id=container_id,
                                container_fr=cntr_pos.container_fr,
                            ),
                            worker_type=WorkerType.TRUCK_OCR_WORKER,
                        )
                elif camera_id == 24 and (plc_info.spreader_40f or plc_info.spreader_45f):
                    for cntr_pos in self.container_pos:
                        self.put_ctx_queue(
                            TruckOCRInputData(
                                camera_id=str(camera_id),
                                image=img,
                                container_id=container_id,
                                container_fr=cntr_pos.container_fr,
                            ),
                            worker_type=WorkerType.TRUCK_OCR_WORKER,
                        )

            # 如果存在引导任务并且是进箱任务并且带箱状态是存在箱子的
            elif truck_load_state not in [TruckLoadState.NONE, TruckLoadState.EMPTY]:
                if camera_id == 38:
                    for cntr_pos in container_pos:
                        self.put_ctx_queue(
                            TruckOCRInputData(
                                camera_id=str(camera_id),
                                image=img,
                                container_id=container_id,
                                container_fr=cntr_pos.container_fr,
                            ),
                            worker_type=WorkerType.TRUCK_CLS_WORKER,
                        )
                elif camera_id == 23 and truck_load_state in [
                    TruckLoadState.FRONT_20,
                    TruckLoadState.REAR_20,
                    TruckLoadState.MIDDLE_20,
                    TruckLoadState.DOUBLE_20,
                ]:
                    for cntr_pos in container_pos:
                        if 1000 < cntr_pos.container_x < 2800:
                            self.logger.info("进箱 20 尺识别")
                            self.put_ctx_queue(
                                TruckOCRInputData(
                                    camera_id=str(camera_id),
                                    image=img,
                                    container_id=container_id,
                                    container_fr=cntr_pos.container_fr,
                                ),
                                worker_type=WorkerType.TRUCK_OCR_WORKER,
                            )
                elif camera_id == 24 and truck_load_state in [TruckLoadState.LARGE_40, TruckLoadState.LARGE_45]:
                    for cntr_pos in container_pos:
                        if 700 < cntr_pos.container_x < 2400:
                            self.logger.info("进箱 40/45 尺识别")
                            self.put_ctx_queue(
                                TruckOCRInputData(
                                    camera_id=str(camera_id),
                                    image=img,
                                    container_id=container_id,
                                    container_fr=cntr_pos.container_fr,
                                ),
                                worker_type=WorkerType.TRUCK_OCR_WORKER,
                            )
            else:
                self._input_empty(camera_id, container_id)

        except Exception as e:
            self.logger.exception(f"Failed to process camera{camera_id} message: {e}")

    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = msg

    def _get_task_truck_id(self):
        guid_task = self.guid_task
        return guid_task.truck_id if guid_task is not None else "none"

    def _input_empty(self, cid: int, container_id: str = ""):
        worker_type: WorkerType = WorkerType.TRUCK_CLS_WORKER if cid == 38 else WorkerType.TRUCK_OCR_WORKER
        self.put_ctx_queue(
            TruckOCRInputData(
                camera_id=str(cid),
                image=None,
                container_id=container_id,
                container_fr="",
            ),
            worker_type=worker_type,
        )

    def _get_container_id(self):
        task_info = self.task_info
        return task_info.container_id if task_info else ""