from algl_person_detect_package.decorator.camera_frame_emulator import CameraFrameEmulator
from multiprocessing import Queue

from rtg_common_package.base.process_base import AlglProcessIOHelper
from algl_truck_detect_package.data_objects import (
    TruckDetectInput,
)
from rtg_algorithm_interfaces.msg import (
    GuidTask,
)
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from ..algl_truck_detect_mul_node_v1_1 import TruckDetectNode as OriginalTruckDetectNode

@CameraFrameEmulator
class TruckDetectNode(OriginalTruckDetectNode):
    def __init__(
        self,
        process_io_helper: AlglProcessIOHelper[TruckDetectInput],
        res_queues: dict[str, Queue],
        car_num_res_queues: dict[str, Queue],
    ):
        super().__init__(process_io_helper, res_queues, car_num_res_queues)
        # 测试用
        self.plc_info = PlcMsg()
        self.plc_info.trolley_pos = 3.5
        self.plc_info.hoist_height = 12.0
        self.plc_info.spreader_20f = True
        self.guid_task = GuidTask(
            in_guid=True,  # 引导状态
            lane_id="00",  # 车道号
            pick_or_drop=1,  # 抓放箱 1-pick 2-drop
            truck_id="MY60",  #
            ignore_truck=False,
            cntr_size=40,
            truck_pos="center",  # front
            truck_type="ITK",
        )