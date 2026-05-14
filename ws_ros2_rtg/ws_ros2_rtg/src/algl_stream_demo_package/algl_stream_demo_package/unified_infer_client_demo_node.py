from time import time
import traceback
from typing import Any
import numpy as np
from rtg_common_package.base.unified_inference_client_base import UnifiedInferenceClientBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import rclpy
from rtg_common_package.ros_server_client import FixedImageRequestContext
from rtg_algorithm_interfaces.action import StreamAction
from action_msgs.srv import CancelGoal
from rtg_dao_package.entity import ModelConfig

from rtg_common_package.action_util import OnnxDetectionResult

from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig

from rtg_common_package.action_util import ActionUtil

class UnifiedInferClientDemoNode(UnifiedInferenceClientBase[AlglGantryCollisionDetectConfig]):
    def __init__(self):
        dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        config = dao.get_by_id(1)
        super().__init__(config)
        self._timer = self.create_timer(1.0, self._timer_callback)

    def _feed_action_feedback(self, result_dict: dict[int, OnnxDetectionResult], model_config: ModelConfig) -> None:
        self.logger.info(f"[{model_config.name}] Feedback received")
        for cam_id, result in result_dict.items():
            self.logger.info(f"  Camera ID: {cam_id}, Detections: {result}")
            self.image_cli.request_image(result.frame_id, result.device_id)

    def _on_image_response(self, r: np.ndarray, ctx: FixedImageRequestContext, **kwargs: Any) -> None:
        self.logger.info(f"Image[{ActionUtil.extract_frame_id(ctx.frame_id)}] response received for camera_id {ctx.cam_id} {ctx.resolution}, daley: {(time() - ctx.stamp):.3f} seconds")

    def _on_action_done(self, result: StreamAction.Result, model_config: ModelConfig) -> None:
        pass

    def _on_action_cancel(self, response: CancelGoal.Response, model_config: ModelConfig) -> None:
        pass

    def _on_action_fail(self, error_msg: str, model_config: ModelConfig) -> None:
        pass

    def _timer_callback(self):
        self.action_dict[ModelEnum.GANTRY_COLLISION_SEG].request_action(set([29]))
        self._timer.cancel()


def main(args=None):
    rclpy.init(args=args)

    from rclpy.executors import ExternalShutdownException
    from rclpy import node
 
    demo_node = UnifiedInferClientDemoNode()
    logger = node.get_logger("unified_infer_demo_node")
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(demo_node)
        executor.spin()
    except KeyboardInterrupt:
        logger.warning(message="Caught KeyboardInterrupt, shutting down unified_infer_demo_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，unified_infer_demo_node 正常退出")
    except Exception as e:
        logger.error(f"unified_infer_demo_node启动失败: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()

def __main__():
    main()