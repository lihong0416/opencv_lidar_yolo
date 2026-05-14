from enum import IntEnum
from typing import Optional, Callable
import uuid
from threading import RLock
from loguru._logger import Logger

from rtg_common_package.action_util import ActionUtil, OnnxDetectionResult
from rclpy.qos import qos_profile_sensor_data
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle, Future
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rtg_algorithm_interfaces.action import StreamAction
from rtg_algorithm_interfaces.msg import ActionRequestDevice
from action_msgs.srv import CancelGoal
from rtg_dao_package.entity import ModelConfig, CameraConfig

from rtg_common_package import ros_utils


class FailedReasonEnum(IntEnum):
    UNKNOW = 0
    SERVER_UNAVAILABLE = 1
    FEEDBACK_EXCEPTION = 2
    GOAL_RESPONSE_EXCEPTION = 3
    GOAL_REJECT = 4
    RESULT_DONE_EXCEPTION = 5
    STALE_GOAL_EXCEPTION = 6


class CancelReasonEnum(IntEnum):
    USER_REQUEST = 0
    EPOCH_MISMATCH = 1
    REPLACED = 2

FEEDBACK_QOS = ros_utils.copy_qos(qos_profile_sensor_data)
FEEDBACK_QOS.depth = 1

class InferActionClient:
    def __init__(
        self,
        node: Node,
        logger: Logger,
        service_config_id: int,
        model_config: ModelConfig,
        feed_callback: Callable[[dict[int, OnnxDetectionResult]], None],
        done_callback: Optional[Callable[[StreamAction.Result], None]] = None,
        cancel_callback: Optional[Callable[[CancelGoal.Response, CancelReasonEnum], None]] = None,
        fail_callback: Optional[Callable[[str, FailedReasonEnum], None]] = None,
    ):
        self.node: Node = node
        self.logger: Logger = logger
        self.service_config_id: int = service_config_id
        self.model_config: ModelConfig = model_config
        self.name: str = model_config.name
        self.cameras: list[CameraConfig] = model_config.get_enabled_camera_configs(self.service_config_id)

        self.feed_callback: Callable[[dict[int, OnnxDetectionResult]], None] = feed_callback
        self.done_callback: Optional[Callable[[StreamAction.Result], None]] = done_callback
        self.cancel_callback: Optional[Callable[[CancelGoal.Response, CancelReasonEnum], None]] = cancel_callback
        self.fail_callback: Optional[Callable[[str, FailedReasonEnum], None]] = fail_callback

        self._cb_group = MutuallyExclusiveCallbackGroup()

        self._action_client: ActionClient = ActionClient(
            node=self.node,
            action_type=StreamAction,
            action_name=self.model_config.topic,
            feedback_sub_qos_profile=FEEDBACK_QOS,
            callback_group=self._cb_group,
        )

        self._send_goal_future: Optional[Future] = None
        self._goal_handle: Optional[ClientGoalHandle] = None
        self._get_result_future: Optional[Future] = None

        self._starting: bool = False

        self._auto_reconnect: bool = True
        self._epoch: int = 0
        self._goal_lock: RLock = RLock()

        self._pending_devices: list[ActionRequestDevice] = []

    def _reset_state_locked(self):
        """必须在持有 self._goal_lock 时调用"""
        self._starting = False
        self._goal_handle = None
        self._send_goal_future = None
        self._get_result_future = None

    def _fail(self, msg: str, failed_reason: FailedReasonEnum):
        self.logger.error(msg)
        if self.fail_callback is not None:
            try:
                self.fail_callback(msg, failed_reason)
            except Exception as e:
                self.logger.error(f"[{self.name}] Exception in fail_callback(reason={failed_reason.name}): {e}")

    def request_action(
        self,
        device_filter: dict[int, list[int]] | set[int] | None = None,
        auto_reconnect: bool = True,
    ) -> bool:
        devices = self._convert_devices(device_filter)
        if not devices:
            self.logger.warning(f"[{self.name}] No devices to request (device_filter={device_filter}).")
            return False

        with self._goal_lock:
            # 新 request 直接覆盖：更新配置 + 作废旧 epoch
            self._auto_reconnect = auto_reconnect
            self._pending_devices.clear()
            self._pending_devices.extend(devices)

            self._epoch += 1
            epoch = self._epoch

            # 如已有 active goal，拿出来锁外取消
            old_gh = self._goal_handle if (self._goal_handle is not None and self._goal_handle.accepted) else None

            # 清本地状态，进入新的 starting
            self._starting = True
            self._goal_handle = None
            self._send_goal_future = None
            self._get_result_future = None

        if old_gh is not None:
            try:
                self.logger.info(f"[{self.name}] New request overrides active goal; cancelling old goal...")
                f: Future = old_gh.cancel_goal_async()
                f.add_done_callback(
                    lambda fut: self._cancel_done_callback(fut, CancelReasonEnum.REPLACED, notify_user=False)
                )
            except Exception as e:
                self.logger.error(f"[{self.name}] Exception while cancelling overridden goal: {e}")

        return self._send_goal(epoch, devices)

    def _convert_devices(self, device_filter: dict[int, list[int]] | set[int] | None) -> list[ActionRequestDevice]:
        cam_ids = set(cam.id for cam in self.cameras)

        if device_filter is None:
            return [ActionRequestDevice(device_id=cam_id) for cam_id in cam_ids]

        if isinstance(device_filter, dict):
            unknown = set(device_filter.keys()) - cam_ids
            if unknown:
                self.logger.warning(f"[{self.name}] Unknown device ids in filter(dict): {sorted(unknown)}")

            return [
                ActionRequestDevice(device_id=dev_id, crop_polygon=crop_polygon)
                for dev_id, crop_polygon in device_filter.items()
                if dev_id in cam_ids
            ]

        # set
        unknown = set(device_filter) - cam_ids
        if unknown:
            self.logger.warning(f"[{self.name}] Unknown device ids in filter(set): {sorted(unknown)}")

        return [ActionRequestDevice(device_id=cam_id) for cam_id in cam_ids if cam_id in device_filter]

    def cancel_action(self):
        with self._goal_lock:
            self._epoch += 1  # 作废所有旧回调（goal_response/result）
            gh = self._goal_handle
            self._auto_reconnect = False
            self._pending_devices.clear()
            self._reset_state_locked()

        if gh is None or not gh.accepted:
            return

        self.logger.info(f"[{self.name}] Cancelling active goal...")
        f: Future = gh.cancel_goal_async()
        # cancel 不做 epoch 过滤：保证 stop 的回执一定能到
        f.add_done_callback(
            lambda fut: self._cancel_done_callback(fut, CancelReasonEnum.USER_REQUEST, notify_user=True)
        )

    def _send_goal(self, epoch: int, devices: list[ActionRequestDevice]) -> bool:
        goal_msg = StreamAction.Goal()
        goal_msg.devices = devices

        self.logger.info(f"[{self.name}] Waiting for action server '{self.model_config.topic}'...")
        ok = self._action_client.wait_for_server(timeout_sec=5.0)
        if not ok:
            with self._goal_lock:
                if epoch != self._epoch:
                    return False
                self._reset_state_locked()
            self._fail(
                f"[{self.name}] Action server '{self.model_config.topic}' not available (timeout).",
                FailedReasonEnum.SERVER_UNAVAILABLE,
            )
            return False

        with self._goal_lock:
            if epoch != self._epoch:
                return False
            if not self._starting:
                self.logger.info(f"[{self.name}] Action server is available, but client is stopped; not sending goal.")
                self._reset_state_locked()
                return False

        self.logger.info(f"[{self.name}] Action server '{self.model_config.topic}' is available. Sending goal...")

        send_future = self._action_client.send_goal_async(goal_msg, feedback_callback=self._feedback_callback)
        send_future.add_done_callback(lambda fut, epoch=epoch: self._goal_response_callback(fut, epoch))
        with self._goal_lock:
            if epoch != self._epoch:
                return False
            self._send_goal_future = send_future

        return True

    def _goal_response_callback(self, future: Future, epoch: int):
        try:
            goal_handle = future.result()
        except Exception as e:
            with self._goal_lock:
                if epoch != self._epoch:
                    return
                self._reset_state_locked()
            self._fail(
                f"[{self.name}] Exception while getting goal handle: {e}", FailedReasonEnum.GOAL_RESPONSE_EXCEPTION
            )
            return

        # epoch 已失效：不写回状态；如果 goal 被接受，尝试自动 cancel（不在锁内调用）
        with self._goal_lock:
            stale = epoch != self._epoch
        if stale:
            try:
                if goal_handle is not None and getattr(goal_handle, "accepted", False):
                    self.logger.info(f"[{self.name}] Stale goal accepted; cancelling it automatically.")
                    cf = goal_handle.cancel_goal_async()
                    cf.add_done_callback(lambda fut: self._cancel_done_callback(fut, CancelReasonEnum.EPOCH_MISMATCH, notify_user=False))
            except Exception as e:
                self._fail(f"[{self.name}] Exception while cancelling stale goal: {e}", FailedReasonEnum.UNKNOW)
            return

        with self._goal_lock:
            if epoch != self._epoch:
                return

            self._starting = False
            self._goal_handle = goal_handle

            if self._goal_handle is None or not self._goal_handle.accepted:
                self._reset_state_locked()
                self._fail(f"[{self.name}] Goal rejected", FailedReasonEnum.GOAL_REJECT)
                return

            self.logger.info(f"[{self.name}] Goal accepted :)")
            self._get_result_future = self._goal_handle.get_result_async()
            if self._get_result_future is not None:
                self._get_result_future.add_done_callback(lambda fut, epoch=epoch: self._result_done_callback(fut, epoch))

    def _result_done_callback(self, future: Future, epoch: int):
        try:
            result_task = future.result()
            if result_task is None:
                return
            
            result: StreamAction.Result = result_task.result
        except Exception as e:
            with self._goal_lock:
                if epoch != self._epoch:
                    return
                self._reset_state_locked()
            self._fail(f"[{self.name}] Exception while getting result: {e}", FailedReasonEnum.RESULT_DONE_EXCEPTION)
            return

        with self._goal_lock:
            if epoch != self._epoch:
                return
            self._reset_state_locked()

        self.logger.info(f"[{self.name}] Received Done result: {result}")
        if self.done_callback is not None:
            try:
                self.done_callback(result)
            except Exception as e:
                self.logger.exception(f"[{self.name}] Exception in done_callback(user): {e}")

    def _feedback_callback(self, feedback_msg):
        try:
            feedback: StreamAction.Feedback = feedback_msg.feedback
            converted_result: dict[int, OnnxDetectionResult] = {
                r.device_id: ActionUtil.convert_detect_result(r) for r in feedback.feedback_result
            }
        except Exception as e:
            self._fail(f"[{self.name}] Exception in feed_callback: {e}", FailedReasonEnum.FEEDBACK_EXCEPTION)
            return

        try:
            self.feed_callback(converted_result)
        except Exception as e:
            self.logger.exception(f"[{self.name}] Exception in feed_callback(user): {e}")

    def _cancel_done_callback(self, future: Future, reason: CancelReasonEnum, notify_user: bool = True):
        try:
            cancel_response: CancelGoal.Response | None = future.result()
            self.logger.info(f"[{self.name}] Cancel response received(reason={reason.name}): {cancel_response}")
        except Exception as e:
            self.logger.exception(f"[{self.name}] Exception while cancelling goal(reason={reason.name}): {e}")
            return

        if notify_user and self.cancel_callback is not None and cancel_response is not None:
            try:
                self.cancel_callback(cancel_response, reason)
            except Exception as e:
                self.logger.exception(f"[{self.name}] Exception in cancel_callback(user): {e}")

    def mark_disconnected(self) -> bool:
        with self._goal_lock:
            if not (
                self._starting
                or self._goal_handle is not None
                or self._send_goal_future is not None
                or self._get_result_future is not None
            ):
                return False

            self._epoch += 1
            self._starting = False
            self._goal_handle = None
            self._send_goal_future = None
            self._get_result_future = None

            return True

    def reconnect(self) -> bool:
        with self._goal_lock:
            if not self.need_auto_reconnect:
                return False
            if self._starting or (self._goal_handle is not None and self._goal_handle.accepted):
                return False
            self._epoch += 1
            epoch = self._epoch
            self._starting = True
            devices = list(self._pending_devices)
            if not devices:
                self._starting = False
                return False

        return self._send_goal(epoch, devices)

    @property
    def is_active(self) -> bool:
        with self._goal_lock:
            return self._starting or (self._goal_handle is not None and self._goal_handle.accepted)

    @property
    def goal_id(self) -> Optional[str]:
        with self._goal_lock:
            gh = self._goal_handle
        if gh is None:
            return None
        return str(uuid.UUID(bytes=bytes(gh.goal_id.uuid)))
    
    @property
    def need_auto_reconnect(self) -> bool:
        with self._goal_lock:
            return self._auto_reconnect
        
    @property
    def server_is_ready(self) -> bool:
        return self._action_client.server_is_ready()
