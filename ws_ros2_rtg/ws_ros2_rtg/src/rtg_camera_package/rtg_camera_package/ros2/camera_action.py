from example_interfaces.srv import AddTwoInts

from rclpy.node import Node
from rclpy.action import ActionServer

class RtgCameraActionServer(Node):

    def __init__(self):
        super().__init__('rtg_camera_action_server')
        self._action_server = ActionServer(
            self,
            AddTwoInts,
            'add_two_ints',
            self.execute_callback
        )

    def execute_callback(self, goal_handle):
        goal_handle.succeed()
        result = AddTwoInts.Result()
        result.sum = goal_handle.request.a + goal_handle.request.b
        return result