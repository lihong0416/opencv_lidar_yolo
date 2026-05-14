from threading import RLock
from typing import cast, Sequence
from ...ros2.visualization_api_node import VisualizationApiNode

from rclpy.publisher import Publisher
from rtg_common_package.data_objects.api_msg import ContainerRecognizeResult
from rtg_algorithm_interfaces.msg import ContainerPos
from ...utils.vi.common_util import covert_ros_recognize_result


class ContainerDetectService:
    def __init__(self, node: VisualizationApiNode) -> None:
        self._node: VisualizationApiNode = node
        self._publisher: Publisher = node._truck_land_pos_publisher
        self._lock: RLock = RLock()

    def query_recognize_result(self) -> ContainerRecognizeResult:
        result = ContainerRecognizeResult.Create_empty()

        truck_ocr_msg = self._node.truck_ocr_msg
        truck_detect_msg = self._node.truck_detect_msg
        container_lock = self._node.container_lock
        container_damage = self._node.container_damage
        container_door_direction = self._node.container_door_direction

        if truck_ocr_msg is not None:
            if truck_detect_msg is not None:
                container_pos = cast(Sequence[ContainerPos], truck_detect_msg.container_pos)
                result.container_size = (
                    container_pos[0].container_size
                    if truck_ocr_msg.container_fr == "front"
                    else container_pos[1].container_size
                )

            result.container_code = truck_ocr_msg.container_code.result
            result.recognize_details["container_code"] = covert_ros_recognize_result(truck_ocr_msg.container_code)
            result.recognize_details["container_iso"] = covert_ros_recognize_result(truck_ocr_msg.container_iso)
            result.recognize_details["container_type"] = covert_ros_recognize_result(truck_ocr_msg.container_type)

        if container_lock is not None:
            result.recognize_details["container_lock"] = covert_ros_recognize_result(container_lock)

        if container_damage is not None:
            result.recognize_details["container_damage"] = covert_ros_recognize_result(container_damage)

        if container_door_direction is not None:
            result.recognize_details["container_door_direction"] = covert_ros_recognize_result(container_door_direction)

        result.has_container = any(res.state != 0 for res in result.recognize_details.values())
        if result.has_container:
            result.update_version = 1
        return result

    def update_truck_container_recognize_result(
        self, result: ContainerRecognizeResult, container_pos: ContainerPos, fr_filter: str
    ) -> None:
        result.has_container = True
        result.container_size = container_pos.container_size
        result.update_version = 1

        truck_ocr_msg = self._node.truck_ocr_msg
        container_lock = self._node.container_lock
        container_damage = self._node.container_damage
        container_door_direction = self._node.container_door_direction

        if truck_ocr_msg is not None and truck_ocr_msg.container_fr == fr_filter:
            result.container_code = truck_ocr_msg.container_code.result
            result.recognize_details["container_code"] = covert_ros_recognize_result(truck_ocr_msg.container_code)
            result.recognize_details["container_iso"] = covert_ros_recognize_result(truck_ocr_msg.container_iso)
            result.recognize_details["container_type"] = covert_ros_recognize_result(truck_ocr_msg.container_type)

        if container_lock is not None:
            result.recognize_details["container_lock"] = covert_ros_recognize_result(container_lock)

        if container_damage is not None:
            result.recognize_details["container_damage"] = covert_ros_recognize_result(container_damage)

        if container_door_direction is not None:
            result.recognize_details["container_door_direction"] = covert_ros_recognize_result(container_door_direction)
