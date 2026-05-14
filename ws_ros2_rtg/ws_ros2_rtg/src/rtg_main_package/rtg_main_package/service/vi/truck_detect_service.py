from threading import RLock
from typing import cast, Sequence
from ...ros2.visualization_api_node import VisualizationApiNode

from rclpy.publisher import Publisher
from rtg_common_package.data_objects.api_msg import (
    TruckRecognizeResult,
    TruckContainerPosition
)
from rtg_algorithm_interfaces.msg import TruckDetectMsg, ContainerPos, GuidRes, TruckLandPos, PickContainerMsg
from ...utils.vi.common_util import covert_ros_recognize_result

from .container_detect_service import ContainerDetectService


class TruckDetectService:
    def __init__(self, node: VisualizationApiNode, container_detect_service: ContainerDetectService) -> None:
        self._node: VisualizationApiNode = node
        self._publisher: Publisher = node._truck_land_pos_publisher
        self._lock: RLock = RLock()
        self.container_detect_service: ContainerDetectService = container_detect_service

    def query_truck_container_pos(self) -> TruckContainerPosition | None:
        msg: TruckDetectMsg | None = self._node.truck_detect_msg
        if msg is None:
            return None

        container_pos = cast(Sequence[ContainerPos], msg.container_pos)

        return TruckContainerPosition(
            lane_id=msg.lane_id,
            has_truck=msg.has_truck,
            truck_x=msg.truck_x,
            truck_y=msg.truck_y,
            truck_z=msg.truck_z,
            truck_t=msg.truck_t,
            container_count=msg.container_count,
            truck_direction=msg.truck_direction.result,
            container1_x=container_pos[0].container_x,
            container1_y=container_pos[0].container_y,
            container1_z=container_pos[0].container_z,
            container1_size=container_pos[0].container_size,
            container1_t=container_pos[0].container_t,
            container2_x=container_pos[1].container_x,
            container2_y=container_pos[1].container_y,
            container2_z=container_pos[1].container_z,
            container2_size=container_pos[1].container_size,
            container2_t=container_pos[1].container_t,
            container_gap=msg.container_gap,
            container_height_not_equal=msg.container_height_not_equal,
        )

    def query_truck_recognize_result(self) -> TruckRecognizeResult:
        msg = self._node.truck_detect_msg
        result = TruckRecognizeResult.Create_empty()
        if msg is None or not msg.region_has_truck:
            return result

        result.has_truck = msg.region_has_truck
        result.lane_id = msg.lane_id
        result.tracking_id = msg.tracking_id
        result.recognize_details = result.recognize_details or {}
        result.recognize_details["truck_id"] = covert_ros_recognize_result(msg.truck_id)
        result.recognize_details["truck_type"] = covert_ros_recognize_result(msg.truck_type)
        result.recognize_details["truck_direction"] = covert_ros_recognize_result(msg.truck_direction)
        result.recognize_details["truck_load_state"] = covert_ros_recognize_result(msg.truck_load_state)
        result.truck_id = msg.truck_id.result
        result.truck_type = msg.truck_type.result
        result.truck_direction = msg.truck_direction.result
        result.truck_load_state = msg.truck_load_state.result

        # 判断前/后箱逻辑
        container_pos = cast(Sequence[ContainerPos], msg.container_pos)

        front_container = container_pos[0]
        rear_container = container_pos[1]

        if rear_container.container_size != 0:
            rear = result.container_on_truck_rear
            self.container_detect_service.update_truck_container_recognize_result(rear, rear_container, "rear")

        if front_container.container_size != 0:
            if (msg.truck_load_state == "010" and front_container.container_size == 20) or front_container.container_size != 20:
                center = result.container_on_truck_center
                self.container_detect_service.update_truck_container_recognize_result(center, front_container, "front")
            else:
                front = result.container_on_truck_front
                self.container_detect_service.update_truck_container_recognize_result(front, front_container, "front")

        return result

    def publish_truck_land_pos_msg(self):
        self.pick_cntr_pos: PickContainerMsg | None = self._node.pick_container_pos
        guid_res = self._node.guid_res or GuidRes()
        plc_info = self._node.plc_info
        # 默认数值计算
        if plc_info is not None and guid_res.car_target_y > 1:
            guid_res.car_target_y = 0.35 + 0.001 * (
                950 - 0.5 * (plc_info.agss1 + plc_info.agss2)
            )

        used_y = guid_res.car_target_y
        if self.pick_cntr_pos is not None:
            # 有检测结果
            if self.pick_cntr_pos.state != 0:
                used_y = self.pick_cntr_pos.target_pos
                
        msg = TruckLandPos(
            row_index=int(0),
            land_type="land",
            land_x=used_y,
            land_y=guid_res.truck_distance,
            land_z=4.1,
            land_t=0.0,
        )
        self._node._truck_land_pos_publisher.publish(msg)