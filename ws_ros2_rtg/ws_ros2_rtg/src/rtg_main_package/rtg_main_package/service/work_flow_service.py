import time
from py_common_package.meta_class import Singleton
from .work_flow_context import RtgWorkFlowContext
from ..ros2.controller_api_node import ControllerApiNode


class RtgWorkFlow(metaclass=Singleton):
    def __init__(self, node: ControllerApiNode):
        self.context: RtgWorkFlowContext = RtgWorkFlowContext()
        self.node: ControllerApiNode = node

