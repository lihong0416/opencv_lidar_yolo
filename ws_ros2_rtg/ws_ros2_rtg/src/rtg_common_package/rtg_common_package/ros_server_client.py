from dataclasses import dataclass
from typing import Optional, Protocol, Any, Union
import time

import numpy as np

from rclpy.client import Client
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from loguru._logger import Logger
from rclpy.task import Future
from rtg_algorithm_interfaces.srv import FixedImage1080pSrv, FixedImage1440pSrv, FixedImage2160pSrv, FixedImage720pSrv
from rtg_algorithm_interfaces.msg import FixedFrameId
from rtg_dao_package.entity import CameraConfig
from rtg_dao_package.enums import CameraResolutionEnum

from rtg_common_package import action_util

FixedImageResponse = Union[
    FixedImage720pSrv.Response,
    FixedImage1080pSrv.Response,
    FixedImage1440pSrv.Response,
    FixedImage2160pSrv.Response,
]


@dataclass(slots=True)
class FixedImageRequestContext:
    cam_id: int
    resolution: CameraResolutionEnum
    frame_id: FixedFrameId
    stamp: float = 0.0


class OnDone(Protocol):
    def __call__(
        self,
        r: np.ndarray,
        ctx: FixedImageRequestContext,
        **kwargs: Any
    ) -> None:
        ...

class OnError(Protocol):
    def __call__(
        self,
        e: Exception,
        ctx: FixedImageRequestContext,
        **kwargs: Any
    ) -> None:
        ...

def convert_response_to_image(response: FixedImageResponse) -> np.ndarray:
    """Convert FixedImageResponse to OpenCV image (numpy ndarray)."""
    total_bytes = response.image.height * response.image.width * 3
    return np.frombuffer(response.image.data[:total_bytes], dtype=np.uint8).reshape((response.image.height, response.image.width, 3))

class FixedImageServerClient:
    def __init__(self, node: Node, logger: Logger, camera_config_list: list[CameraConfig], on_done: OnDone, on_error: Optional[OnError] = None) -> None:
        self.node: Node = node
        self.logger: Logger = logger
        self.camera_config_dict: dict[int, CameraConfig] = {cam_cfg.id: cam_cfg for cam_cfg in camera_config_list}
        self._on_done: OnDone = on_done
        self._on_error: OnError = on_error or self._default_on_error
        self.cli_dict: dict[CameraResolutionEnum, Client] = {
            CameraResolutionEnum.HD_720P: node.create_client(FixedImage720pSrv, "/srv/image_720p", callback_group=ReentrantCallbackGroup()),
            CameraResolutionEnum.FHD_1080P: node.create_client(FixedImage1080pSrv, "/srv/image_1080p", callback_group=ReentrantCallbackGroup()),
            CameraResolutionEnum.QHD_1440P: node.create_client(FixedImage1440pSrv, "/srv/image_1440p", callback_group=ReentrantCallbackGroup()),
            CameraResolutionEnum.UHD_2160P: node.create_client(FixedImage2160pSrv, "/srv/image_2160p", callback_group=ReentrantCallbackGroup()),
        }

        # 记录当前正在请求的设备和时间，避免重复请求导致资源浪费和性能问题 concurrency
        self.device_call_dict: dict[int, float] = {}
        self.device_call_threshold_sec: float = 2.0 

    def request_image(self, frame_id: FixedFrameId, cam_id: int, need_rectify: bool = False, is_concurrency: bool = False, **kwargs: Any) -> bool:
        if not is_concurrency and cam_id in self.device_call_dict:
            if (time.time() - self.device_call_dict[cam_id]) < self.device_call_threshold_sec:  # 阈值内重复请求视为重复请求
                frame_id_str = action_util.ActionUtil.extract_frame_id(frame_id)
                self.logger.debug(f"Camera {cam_id} is already being requested. Skipping duplicate request. frame_id: {frame_id_str}")
                return False

        resolution = self.get_resolution_by_id(cam_id)
        if resolution is None:
            self.logger.error(f"Camera resolution not found for cam_id: {cam_id}")
            return False
        client = self.get_client_by_resolution(resolution)
        if client is None:
            self.logger.error(f"ImageClient not found for resolution: {resolution}")
            return False

        if not client.service_is_ready():
            self.logger.warning("service not ready")
            return False

        ctx = FixedImageRequestContext(
            cam_id=cam_id,
            resolution=resolution,
            frame_id=frame_id,
        )
        # print(resolution)
        request = client.srv_type.Request()
        request.frame_id = frame_id
        request.need_rectify = need_rectify 
        fut = client.call_async(request)
        fut.add_done_callback(lambda f, _ctx=ctx, _kwargs=kwargs: self._handle_done(f, _ctx, **_kwargs))
        self.device_call_dict[cam_id] = time.time()
        return True

    def _handle_done(self, fut: Future, ctx: FixedImageRequestContext, **kwargs: Any) -> None:
        try:
            resp: FixedImageResponse = fut.result()
            stamp = resp.image.stamp
            ctx.stamp = stamp.sec + stamp.nanosec * 1e-9
            self._on_done(convert_response_to_image(resp), ctx, **kwargs)
            self.device_call_dict.pop(ctx.cam_id, None)
        except Exception as e:
            self._on_error(e, ctx, **kwargs)
            self.device_call_dict.pop(ctx.cam_id, None)

    def get_resolution_by_id(self, cam_id: int) -> Optional[CameraResolutionEnum]:
        cam_config = self.camera_config_dict.get(cam_id, None)
        if cam_config is None:
            return None
        return cam_config.resolution

    def get_client_by_resolution(self, resolution: CameraResolutionEnum) -> Optional[Client]:
        return self.cli_dict.get(resolution, None)

    def _default_on_error(self, e: Exception, ctx: FixedImageRequestContext, **kwargs: Any) -> None:
        self.logger.exception(f"ImageClient{ctx.cam_id} recv image failed. resolution: {ctx.resolution}, message: {e}")