from example_interfaces.srv import AddTwoInts

from rclpy.node import Node


class RtgCameraService(Node):

    def __init__(self):
        super().__init__('rtg_camera_service')
        self.srv = self.create_service(AddTwoInts, 'add_two_ints', self.add_two_ints_callback)

    def add_two_ints_callback(self, request, response):
        response.sum = request.a + request.b
        self.get_logger().info('Incoming request\na: %d b: %d' % (request.a, request.b))

        return response