from abc import abstractmethod
from time import sleep
from typing import Any
import numpy as np
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from rtg_dao_package.entity import AlgorithmServiceConfig
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package.exception_monitor import DEFAULT_EXCEPTION_TOPIC
from rtg_dao_package.enums import DeviceTypeEnum

from rtg_common_package.ros_server_client import FixedImageRequestContext, FixedImageServerClient

from rtg_common_package.ros_utils import init_msg_publisher

from rclpy.publisher import Publisher
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rclpy.timer import Timer
from rtg_algorithm_interfaces.msg import ActionHeartbeat
from rtg_algorithm_interfaces.action import StreamAction
from action_msgs.srv import CancelGoal
from rtg_common_package.ros_action_client import InferActionClient, FailedReasonEnum, CancelReasonEnum

from rtg_common_package.action_util import OnnxDetectionResult

from rtg_dao_package.entity import ModelConfig, DeviceConfig

from rtg_common_package.base.sub_node_base import TConfig


class UnifiedInferenceClientBase(AlgorithmServiceNodeWithExceptionReporter[TConfig]):
    def __init__(
        self,
        algorithm_service_config: AlgorithmServiceConfig,
        exception_topic: str = DEFAULT_EXCEPTION_TOPIC,
        heartbeat_check_interval: float = 0.5,
        heartbeat_timeout_threshold: float = 0.24,
        enable_node_exit_reporting: bool = True,
        auto_register_devices: bool = True,
        register_black_set: set[str] | None = None,
    ):
        super().__init__(
            algorithm_service_config,
            exception_topic,
            heartbeat_check_interval,
            heartbeat_timeout_threshold,
            enable_node_exit_reporting,
            auto_register_devices,
            self._get_black_set(register_black_set, algorithm_service_config),
        )

        self._init_server_client()
        self._init_action_client()
        self._init_action_heartbeat_publisher()
        self._init_reconnect_timer()

    def init_devices(self, device_list: list[DeviceConfig]) -> None:
        pass

    def _get_black_set(
        self, register_black_set: set[str] | None, algorithm_service_config: AlgorithmServiceConfig
    ) -> set[str]:
        camera_black_set = set(
            [
                device.name
                for device in algorithm_service_config.device_list
                if device.type == DeviceTypeEnum.CAMERA and device.enabled
            ]
        )
        return register_black_set.union(camera_black_set) if register_black_set else camera_black_set

    def _init_server_client(self) -> None:
        self.image_cli: FixedImageServerClient = FixedImageServerClient(
            node=self,
            logger=self.logger,
            camera_config_list=self.config.get_enabled_camera_configs(),
            on_done=self._on_image_response,
            on_error=self._on_image_error,
        )

    def _init_action_client(self) -> None:
        self.action_dict: dict[ModelEnum, InferActionClient] = {}
        for model_config in self.config.get_enabled_model_configs():
            if ModelEnum(model_config.name) in self.action_dict:
                continue

            action_client = InferActionClient(
                node=self,
                logger=self.logger,
                service_config_id=self.config.id,
                model_config=model_config,
                feed_callback=lambda result_dict, config=model_config: self._feed_action_feedback(result_dict, config),
                done_callback=lambda result, config=model_config: self._on_action_done(result, config),
                cancel_callback=lambda response, cancel_reason, config=model_config: self._on_action_cancel(
                    response, cancel_reason, config
                ),
                fail_callback=lambda error_msg, failed_reason, config=model_config: self._on_action_fail(
                    error_msg, failed_reason, config
                ),
            )
            self.action_dict[ModelEnum(model_config.name)] = action_client

    def _init_action_heartbeat_publisher(self) -> None:
        self._ahb_publisher: Publisher = init_msg_publisher(
            node=self, msg_type=ActionHeartbeat, topic="/action/heartbeat"
        )
        self._action_heatbeat_timer: Timer = self.create_timer(
            timer_period_sec=2, callback=self._action_heatbeat_callback, callback_group=MutuallyExclusiveCallbackGroup()
        )

    def _init_reconnect_timer(self) -> None:
        self._action_reconnect_timer: Timer = self.create_timer(
            timer_period_sec=0.1,
            callback=self._action_reconnect_callback,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def _action_reconnect_callback(self) -> None:
        for ac in self.action_dict.values():
            if not ac.need_auto_reconnect:
                continue

            if not ac.server_is_ready:
                ac.mark_disconnected()
                continue

            if not ac.is_active:
                ac.reconnect()

    def _action_heatbeat_callback(self) -> None:
        for action_client in self.action_dict.values():
            if not action_client.is_active:
                continue

            goal_id: str | None = action_client.goal_id
            if goal_id is None:
                continue

            ahb_msg = ActionHeartbeat()
            ahb_msg.goal_id = goal_id
            self._ahb_publisher.publish(ahb_msg)

    @abstractmethod
    def _feed_action_feedback(
        self, detect_result_dict: dict[int, OnnxDetectionResult], model_config: ModelConfig
    ) -> None:
        raise NotImplementedError()

    @abstractmethod
    def _on_image_response(self, r: np.ndarray, ctx: FixedImageRequestContext, **kwargs: Any) -> None:
        raise NotImplementedError()

    def _on_action_done(self, result: StreamAction.Result, model_config: ModelConfig) -> None:
        pass

    def _on_action_cancel(
        self, response: CancelGoal.Response, cancel_reason: CancelReasonEnum, model_config: ModelConfig
    ) -> None:
        pass

    def _on_action_fail(self, error_msg: str, failed_reason: FailedReasonEnum, model_config: ModelConfig) -> None:
        pass

    def _on_image_error(self, e: Exception, ctx: FixedImageRequestContext, **kwargs: Any) -> None:
        self.logger.exception(f"ImageClient{ctx.cam_id} recv image failed. resolution: {ctx.resolution}, message: {e}")

    def destroy_node(self):
        for action in self.action_dict.values():
            action.cancel_action()

        sleep(3)
        super().destroy_node()
