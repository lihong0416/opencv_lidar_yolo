from threading import RLock
from ...ros2.visualization_api_node import VisualizationApiNode

from rclpy.publisher import Publisher
from rtg_algorithm_interfaces.msg import GuidTask
from rtg_common_package.data_objects.api_msg import GuideMission, GuideStatus


class TruckGuideService:
    def __init__(self, node: VisualizationApiNode) -> None:
        self._node: VisualizationApiNode = node
        self._publisher: Publisher = node._guid_task_publisher
        self.current_task: GuidTask | None = None
        self._lock: RLock = RLock()
        self.empty_sent_after_stop: bool = True

    def start_task(self, guide_mission: GuideMission) -> None:
        task = GuidTask(
            lane_id=guide_mission.lane_id,
            in_guid=True,
            pick_or_drop=guide_mission.pick_or_drop,
            truck_id=guide_mission.truck_id,
            ignore_truck=guide_mission.ignore_truck,
            cntr_size=guide_mission.cntr_size,
            truck_pos=guide_mission.truck_pos,
            truck_type=guide_mission.truck_type,
        )
        with self._lock:
            self._node.guid_res = None
            self.current_task = task
            self.empty_sent_after_stop = False
            self._publisher.publish(task)

    def stop_task(self, lane_id: str) -> None:
        with self._lock:
            task = self.current_task
            self.current_task = None
            self.empty_sent_after_stop = False
            
            task = task or GuidTask()
            task.lane_id = lane_id
            task.in_guid = False
            self._publisher.publish(task)

    def query_status(self, lane_id: str | None = None) -> GuideStatus:
        with self._lock:
            task = self.current_task
            guid_res = self._node.guid_res

        lane_id = task.lane_id if task else "00"
        
        if task is None or guid_res is None:
            return GuideStatus.Create_empty(lane_id)

        return GuideStatus(
            lane_id=lane_id,
            state=guid_res.guid_state,
            truck_distance=guid_res.truck_distance,
            truck_move_direction=guid_res.truck_move_direction,
            has_truck=guid_res.has_truck,
            is_on_position=guid_res.is_on_position,
        )

    def has_task(self) -> bool:
        with self._lock:
            return self.current_task is not None