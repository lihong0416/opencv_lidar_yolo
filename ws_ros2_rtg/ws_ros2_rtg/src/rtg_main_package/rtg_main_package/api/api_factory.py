from rtg_common_package.base.zmq_api_base import ZmqApiNodeBase
from rtg_dao_package.entity import ApiConfig
from ..ros2.visualization_api_node import VisualizationApiNode
from ..ros2.controller_api_node import ControllerApiNode


class ApiFactory:
    @staticmethod
    def Create(config: ApiConfig) -> ZmqApiNodeBase:
        match config.name:
            case ControllerApiNode.node_name:
                from .controller_api import ControllerApi
                node = ControllerApiNode()
                return ControllerApi(config, node)
            case VisualizationApiNode.node_name:
                from .visualization_api import VisualizationApi
                node = VisualizationApiNode()
                return VisualizationApi(config, node)
            
        raise Exception(f"没有匹配的API实现 name:{config.name}")
            