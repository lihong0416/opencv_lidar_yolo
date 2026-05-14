from copy import deepcopy
from queue import Empty
from multiprocessing import Queue

from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_common_package.base.process_base import AlglProcessIOHelper
from algl_truck_detect_package.data_objects import (
    TruckDetectResult,
    TruckAlglResult,
    TruckDetectInput,
    TruckGuidResult,
    TruckDetectOutput,
    TruckCarNumOutput,
    DetectState,
    GuidState,
)
from algl_truck_detect_package.utils.common_util import (
    create_recognize_result,
    create_container_pos,
    get_guid_on_position_distance,
    is_out_camera_blind_spot,
    select_best_truck_algl_res,
)
from rtg_common_package.condition_utils import is_hoist_lowering, is_trolley_on_lane
from py_common_package.utils.dict_util import make_obj_map
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from algl_truck_detect_package.services.TruckGuidService import match_guid_task_with_load_state
from rtg_algorithm_interfaces.msg import (
    TruckDetectMsg,
    GuidTask,
    TaskInfoMsg,
    GuidRes,
    ExecStatusMsg,
)
from rtg_common_package.base.camera_base import FrameStruct
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.publisher import Publisher
import traceback
from rclpy.qos import qos_profile_sensor_data
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
from algl_truck_detect_package.services.TruckResultStabService import DetectResultGlobalStabilizer


class TruckDetectNode(AlgorithmServiceNodeWithExceptionReporter[AlglTruckDetectConfig]):
    def __init__(
        self,
        process_io_helper: AlglProcessIOHelper[TruckDetectInput],
        res_queues: dict[str, Queue],
        car_num_res_queues: dict[str, Queue],
    ):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(9))

        qos_profile_sensor_data.depth = 1
        self.truck_detect_publisher: Publisher = self.create_publisher(
            msg_type=TruckDetectMsg, topic="/algl/TruckDetectMsg", qos_profile=qos_profile_sensor_data
        )
        self.guid_res_publisher: Publisher = self.create_publisher(
            msg_type=GuidRes, topic="/algl/GuidRes", qos_profile=qos_profile_sensor_data
        )
        self._init_guid_task_subscriber()
        self._init_exec_status_subscriber()
        self._init_task_info_subscriber()

        self.timer = self.create_timer(
            timer_period_sec=0.1, callback=self._timer_callback, callback_group=MutuallyExclusiveCallbackGroup()
        )

        self.process_io_helper: AlglProcessIOHelper[TruckDetectInput] = process_io_helper
        self.res_queue_dict: dict[str, Queue] = res_queues
        self.car_num_res_queue_dict: dict[str, Queue] = car_num_res_queues

        self.car_num_res_dict: dict[str, TruckAlglResult] = make_obj_map(
            TruckAlglResult, self.ALGL_CONFIG.CAMERA_ID_TUPLE
        )
        self.det_res_dict: dict[str, TruckDetectResult | None] = {cid: None for cid in self.ALGL_CONFIG.CAMERA_ID_TUPLE}
        self.guid_res_dict: dict[str, TruckGuidResult | None] = {cid: None for cid in self.ALGL_CONFIG.CAMERA_ID_TUPLE}

        self.plc_info: PlcMsg | None = None

        self.det_res_stabilizer: DetectResultGlobalStabilizer = DetectResultGlobalStabilizer()
        self.last_guid_res: TruckGuidResult | None = None

        self.global_on_position_count = 0
        self.global_off_position_count = 0

        self.guid_task: GuidTask | None = None
        self.task_info: TaskInfoMsg | None = None
        self.exec_status: ExecStatusMsg | None = None


    def _init_guid_task_subscriber(
        self,
    ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 1
        self.guid_task_subscriber = self.create_subscription(
            msg_type=GuidTask,
            topic="/algl/GuidTask",
            callback=self._guid_task_callback,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group,
        )

    def _init_exec_status_subscriber(
        self,
    ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 2
        self.exec_status_subscriber = self.create_subscription(
            msg_type=ExecStatusMsg,
            topic="/rtg/task_exec_status",
            callback=self._exec_status_callback,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group,
        )

    def _exec_status_callback(self, msg: ExecStatusMsg):
        self.exec_status = msg

    def _init_task_info_subscriber(self):
        self.guid_task_subscriber = self.create_subscription(
            msg_type=TaskInfoMsg,
            topic="/algl/TaskInfoMsg",
            callback=self._task_info_callback,
            qos_profile=10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def _guid_task_callback(self, msg: GuidTask):
        # bool in_guid # 是否处于引导任务中
        # string lane_id # 车道id 默认为0
        # int32 pick_or_drop # 抓箱or放箱 抓放类型 1=抓 2=放
        # string truck_id # 任务中集卡车号
        # bool ignore_truck # 是否忽略集卡车号进行引导
        # int32 cntr_size # 20/40/45
        # string truck_pos # front=前 center=中 rear=后
        # string truck_type # ITK内集卡，OTK外集卡，AIV无人车
        if msg.in_guid:
            self.guid_task = msg
            self.logger.info(f"recv guide task: {msg}")
        else:
            self.guid_task = None
            self.logger.info(f"stop guide task: {msg}")

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if self.plc_info is None or frame is None:
                return

            current_det_res = self.det_res_stabilizer.current
            payload = TruckDetectInput(
                self.guid_task,
                self.plc_info,
                current_det_res.truck_direction,
                current_det_res.truck_load_state,
                current_det_res.truck_type
            )
            self.process_io_helper.put_input(frame.frame, payload, str(camera_id))
        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {traceback.format_exc()}")

    def _timer_callback(self):
        plc_info = self.plc_info
        if plc_info is None:
            return
        
        guid_task = self.guid_task

        try:
            self.update_output()

            self.logger.debug("=======================================================")

            fused_det_res = self._fuse_det_result(self.car_num_res_dict, plc_info)
            stable_det_res = self.det_res_stabilizer.update(fused_det_res)
            if not stable_det_res.has_truck:
                self._reset_car_num_res_dict()
            self._publish_fused_det_msg(stable_det_res)
            self.logger.debug(f"det_res: {stable_det_res}")

            if guid_task is None:
                self._reset_guid_history()
                return

            fused_guid_res = TruckGuidResult()
            if not match_guid_task_with_load_state(stable_det_res.truck_load_state.result, guid_task):
                fused_guid_res.set_err()
                self.logger.warning(f"guid task not match truck load state")
            else:
                fused_guid_res = self._fuse_guid_result(stable_det_res, guid_task, plc_info)
            self.last_guid_res = fused_guid_res
            self._publish_fused_guid_msg(fused_guid_res, stable_det_res)

            extra_info = ""
            if self.plc_info is not None:
                extra_info += f"\ntrolley_pos: {self.plc_info.trolley_pos:.2f} \nhoist_height: {self.plc_info.hoist_height:.2f}"
            self.logger.debug(f"guid_res: {fused_guid_res} {extra_info}")
        except:
            self.logger.exception("Faild to process timer callback")

    def _task_info_callback(self, msg: TaskInfoMsg):
        if msg.task_id:
            self.task_info = msg
            self.logger.info(f"recv task info: {msg}")
        else:
            self.task_info = None
            self.logger.info(f"stop task: {msg}")

    def update_output(self):
        # 定时获取识别结果更新
        for cid, q in self.res_queue_dict.items():
            try:
                det_output: TruckDetectOutput = q.get_nowait()
                self.det_res_dict[cid] = det_output.det_res
                self.guid_res_dict[cid] = det_output.guid_res
            except Empty:
                continue

        for cid, q in self.car_num_res_queue_dict.items():
            try:
                car_num_output: TruckCarNumOutput = q.get_nowait()
                self.car_num_res_dict[cid] = car_num_output.result
            except Empty:
                continue

    def _fuse_det_result(self, car_num_res_dict: dict[str, TruckAlglResult], plc_info: PlcMsg) -> TruckDetectResult:
        fused_res = deepcopy(self.det_res_stabilizer.current)
        valid_dict = {cid: res for cid, res in self.det_res_dict.items() if res is not None and is_out_camera_blind_spot(plc_info, cid)}

        if not valid_dict:
            fused_res.state = DetectState.UNRELIABLE
            return fused_res

        fused_res.state = DetectState.RELIABLE
        candidate_dict = {cid: res for cid, res in valid_dict.items() if res.has_truck}
        fused_res.has_truck = len(candidate_dict) > 0

        if not fused_res.has_truck:
            fused_res = TruckDetectResult()
            return fused_res

        fused_res.region_has_truck = any(v.region_has_truck for v in candidate_dict.values())
        fused_res.anti_truck_cabin_smash = any(v.anti_truck_cabin_smash for v in candidate_dict.values())
        fused_res.truck_head_conf = max(candidate_dict.values(), key=lambda x: x.truck_head_conf).truck_head_conf

        _selected_truck_id_key = select_best_truck_algl_res(car_num_res_dict)
        if _selected_truck_id_key is not None:
            selected_truck_id = car_num_res_dict[_selected_truck_id_key]
            if self.task_info is None or self.task_info.truck_id == selected_truck_id.result:
                fused_res.truck_id = selected_truck_id

        _selected_truck_direction_key = select_best_truck_algl_res({k: v.truck_direction for k, v in candidate_dict.items()})
        if _selected_truck_direction_key is not None:
            fused_res.truck_direction = candidate_dict[_selected_truck_direction_key].truck_direction

        _selected_truck_type_key = select_best_truck_algl_res({k: v.truck_type for k, v in candidate_dict.items()})
        if _selected_truck_type_key is not None:
            fused_res.truck_type = candidate_dict[_selected_truck_type_key].truck_type

        selected_truck_load_state_key = select_best_truck_algl_res({k: v.truck_load_state for k, v in candidate_dict.items()})
        if selected_truck_load_state_key is not None:
            selected_res = candidate_dict[selected_truck_load_state_key]
            fused_res.truck_load_state = selected_res.truck_load_state
            fused_res.container_count = selected_res.container_count
            fused_res.container_pos = selected_res.container_pos
            fused_res.container_gap = selected_res.container_gap
            fused_res.container_height_not_equal = selected_res.container_height_not_equal

        _38_res = candidate_dict.get("38")
        if _38_res is not None:
            fused_res.truck_x = _38_res.truck_x
            fused_res.truck_y = _38_res.truck_y
            fused_res.truck_z = _38_res.truck_z
            fused_res.truck_t = _38_res.truck_t
            fused_res.lane_id = _38_res.lane_id
            fused_res.tracking_id = _38_res.tracking_id

        return fused_res

    def _fuse_guid_result(self, fused_det_res: TruckDetectResult, guid_task: GuidTask, plc_info: PlcMsg) -> TruckGuidResult:        
        fused_res = self.last_guid_res or TruckGuidResult()
        valid_dict = {cid: res for cid, res in self.guid_res_dict.items() if res is not None and is_out_camera_blind_spot(plc_info, cid)}

        if not valid_dict:
            fused_res.state = DetectState.UNRELIABLE
            return fused_res

        fused_res.state = DetectState.RELIABLE

        if not fused_det_res.region_has_truck or all(res.guid_state == GuidState.UNGUID for res in valid_dict.values()):
            fused_res = TruckGuidResult()
            return fused_res

        if all(res.guid_state == GuidState.GUID_ERR for res in valid_dict.values()):
            fused_res.set_err()
            return fused_res

        can_use_c8 = (
            "19" in valid_dict
            and valid_dict["19"].guid_state in [GuidState.GUIDING, GuidState.GUID_POSITION]
        )
        can_use_c9 = (
            "20" in valid_dict
            and valid_dict["20"].guid_state in [GuidState.GUIDING, GuidState.GUID_POSITION]
        )

        if fused_det_res.truck_direction.result == "right":
            preferred = [("19", can_use_c8), ("20", can_use_c9)]
        elif fused_det_res.truck_direction.result == "left":
            preferred = [("20", can_use_c9), ("19", can_use_c8)]
        else:
            preferred = []

        ref_ok = False
        for key, flag in preferred:
            if flag:
                if key in valid_dict and abs(valid_dict[key].truck_distance) < 0.5:
                    ref_ok = True
                break

        can_use_c22 = (
            "38" in valid_dict
            and valid_dict["38"].guid_state in [GuidState.GUIDING, GuidState.GUID_POSITION]
            and (
                (not can_use_c8 and not can_use_c9)
                or ref_ok
            )
        )
        
        guid_strategy_list = [("38", can_use_c22)]
        guid_strategy_list.extend(preferred)

        for key, flag in guid_strategy_list:
            if flag:
                self.logger.debug(f"select cam{key} guid_res")
                fused_res = valid_dict[key]
                break
        else:
            #     fused_res = next(iter(valid_dict.values()))
            self.logger.warning("can not select guid result")
            fused_res.set_err()
            return fused_res

        self._update_guid_state_with_fused(fused_res, guid_task, plc_info)
        return fused_res

    def _update_guid_state_with_fused(
        self,
        fused_res: TruckGuidResult,
        guid_task: GuidTask,
        plc_info: PlcMsg,
        max_safety_distance: float = 0.3,
    ) -> None:
        # 出位阈值
        out_dist = get_guid_on_position_distance(guid_task) + 0.05

        dist = fused_res.truck_distance
        prev_raw = self.last_guid_res.guid_state if self.last_guid_res else GuidState.GUIDING

        if prev_raw in (GuidState.GUID_ERR, GuidState.UNGUID):
            self.global_on_position_count = 0
            self.global_off_position_count = 0
            prev_state = GuidState.GUIDING
        else:
            prev_state = prev_raw

        # 2. 计数
        if fused_res.is_on_position:
            self.global_on_position_count += 1
            self.global_off_position_count = 0
        else:
            self.global_on_position_count = 0
            if prev_state == GuidState.GUID_POSITION and dist >= out_dist:
                self.global_off_position_count += 1
            else:
                self.global_off_position_count = 0

        # 3. 安全逻辑
        if is_trolley_on_lane(plc_info) and is_hoist_lowering(plc_info) and dist >= max_safety_distance:
            fused_res.guid_state = GuidState.GUIDING
            self.global_on_position_count = 0
            self.global_off_position_count = 0
            return

        # 4. 状态转换
        if prev_state == GuidState.GUID_POSITION:
            if self.global_off_position_count >= 6:
                fused_res.guid_state = GuidState.GUIDING
                self.global_on_position_count = 0
                self.global_off_position_count = 0
            else:
                fused_res.guid_state = GuidState.GUID_POSITION
            return

        if self.global_on_position_count >= 6:
            fused_res.guid_state = GuidState.GUID_POSITION
        else:
            fused_res.guid_state = GuidState.GUIDING

    def _publish_fused_det_msg(self, fused_det_res: TruckDetectResult) -> None:
        msg = TruckDetectMsg()
        # 批量从 det_res 设置属性
        fields = [
            "has_truck",
            "region_has_truck",
            "tracking_id",
            "lane_id",
            "truck_x",
            "truck_y",
            "truck_z",
            "truck_t",
            "container_count",
            "anti_truck_cabin_smash",
            "state",
            "container_gap",
            "container_height_not_equal",
        ]
        for field in fields:
            setattr(msg, field, getattr(fused_det_res, field))

        msg.truck_id = create_recognize_result(fused_det_res.truck_id, "truck_id")
        msg.truck_direction = create_recognize_result(fused_det_res.truck_direction, "truck_direction")
        msg.truck_load_state = create_recognize_result(fused_det_res.truck_load_state, "truck_load_state")
        msg.truck_type = create_recognize_result(fused_det_res.truck_type, "truck_type")
        msg.container_pos = [create_container_pos(fused_det_res.container_pos, "cntr1")]
        msg.container_pos.append(create_container_pos(fused_det_res.container_pos, "cntr2"))

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"truck_detect_frame"
        self.truck_detect_publisher.publish(msg)

    def _publish_fused_guid_msg(self, fused_guid_res: TruckGuidResult, fused_det_res: TruckDetectResult) -> None:
        msg = GuidRes()
        fields = ["guid_state", "truck_distance", "truck_move_direction", "car_target_y", "is_on_position"]
        for field in fields:
            setattr(msg, field, getattr(fused_guid_res, field))

        msg.has_truck = fused_det_res.region_has_truck

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"guid_res"
        self.guid_res_publisher.publish(msg)

    def _reset_car_num_res_dict(self):
        self.car_num_res_dict = make_obj_map(TruckAlglResult, self.ALGL_CONFIG.CAMERA_ID_TUPLE)

    def _reset_guid_history(self):
        self.last_guid_res = None
        self.global_on_position_count = 0
        self.global_off_position_count = 0

    def _plc_callback(self, msg: PlcMsg):
        """
        img_gantry_deviation/gantry_angle
        """
        self.plc_info = msg
