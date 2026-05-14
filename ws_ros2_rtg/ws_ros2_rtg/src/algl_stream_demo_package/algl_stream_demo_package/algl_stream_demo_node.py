import time
from typing import Optional

from regex import F
from torch import rand
import rclpy
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle, Future
from rclpy.node import Node
from rtg_algorithm_interfaces.action import StreamAction
from action_msgs.srv import CancelGoal
from rtg_dao_package.entity_manager import ModelConfigDao
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rtg_algorithm_interfaces.srv import FixedImage2160pSrv
from rtg_algorithm_interfaces.msg import FixedFrameId, ActionFeedbackResult, ActionRequestDevice

class StreamDemoNode(Node):
    def __init__(self, device_ids, action_name):
        super().__init__('algl_stream_demo_node')
        self.model_dao: ModelConfigDao = ModelConfigDao()
        model_list = self.model_dao.get_all_with_devices()

        self.device_ids = device_ids
        self._action_client = ActionClient(self, StreamAction, action_name)
        self._send_goal_future: Optional[Future] = None
        self._goal_handle: Optional[ClientGoalHandle] = None
        self._feedback_count = 0

        self.timer = self.create_timer(5.0, self.timer_callback)

        self.qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,    # 可靠传输（关键数据）
            history=HistoryPolicy.KEEP_LAST,           # 保留最后N条消息
            depth=10  # 队列深度
        )
        
        # self.img_subscription = self.create_subscription(
        #     FixedImage4K,
        #     '/action/fixed_image_topic',
        #     self.fixed_image_callback,
        #     self.qos_profile,
        # )

        self.client = self.create_client(FixedImage2160pSrv, '/srv/image_2160p')
        
        # 等待服务上线
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('等待服务端...')
        
        # 构造请求
        frame_id = FixedFrameId()
        frame_id.len = len('cam15_1767974990_9')
        frame_id.bytes[0:frame_id.len] = bytearray('cam15_1767974990_9', 'utf-8')
        

        self.request = FixedImage2160pSrv.Request(frame_id=frame_id)
        # 发送异步请求（非阻塞）
        # self.send_async_request()

    def send_async_request(self):
        self.get_logger().info('发送异步请求...')
        # 异步调用，指定回调函数
        future = self.client.call_async(self.request)
        future.add_done_callback(self.response_callback)

    def response_callback(self, future):
        """响应回调函数（请求完成后自动调用）"""
        try:
            response = future.result()
            image = response.image
            if image.frame_id.len == 0:
                self.get_logger().info('未找到对应帧ID的图片！')
                return
            
            self.get_logger().info('异步请求成功！')
            print(image)
            # # 解析图片（同同步调用）
            # img_data = np.frombuffer(response.data, dtype=np.uint8)
            # cv2.imwrite('async_image.jpg', img)
            current_time_sec = self.get_clock().now().nanoseconds / 1e9
            msg_time_sec = image.stamp.sec + image.stamp.nanosec / 1e9
            latency = current_time_sec - msg_time_sec
            print(f'FixedImage received, latency: {latency:.6f} seconds')
        except Exception as e:
            self.get_logger().error(f'异步请求失败：{e}')

    def send_goal(self):
        goal_msg = StreamAction.Goal()
        for device_id in self.device_ids:
            device = ActionRequestDevice()
            device.device_id = device_id
            goal_msg.devices.append(device)

        self._action_client.wait_for_server()

        self._send_goal_future = self._action_client.send_goal_async(goal_msg, feedback_callback=self.feedback_callback)

        self._send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        self._goal_handle = future.result()
        if self._goal_handle is None or not self._goal_handle.accepted:
            self.get_logger().info('Goal rejected :(')
            self._goal_handle = None
            return

        self.get_logger().info('Goal accepted :)')
        self._get_result_future = self._goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.result_done_callback)

    def result_done_callback(self, future):
        result: StreamAction.Result = future.result().result
        self.get_logger().info(f'Received Done result: {result}')

    def feedback_callback(self, feedback_msg):
        feedback: StreamAction.Feedback = feedback_msg.feedback
        current_timestamp = round(time.time() * 1e6)

        for item in feedback.feedback_result:
            latency = current_timestamp - (item.stamp.sec * 1e6 + item.stamp.nanosec / 1e3)
            frame_id = item.frame_id.bytes[0:item.frame_id.len].tobytes().decode('utf-8')
            device_id = item.device_id

            print(item.keypoints_rows)
            print(item.keypoints_cols)
            for i in range(item.bboxes_rows):
                x, y, w, h = 0, 0, 0, 0
                for j in range(item.bboxes_cols):
                    x = item.bboxes_data[i * item.bboxes_cols + j]
                    y = item.bboxes_data[i * item.bboxes_cols + j]
                    w = item.bboxes_data[i * item.bboxes_cols + j]
                    h = item.bboxes_data[i * item.bboxes_cols + j]
                self.get_logger().info(f'Class Name: {item.class_names[i]}, Conf: {item.scores[i]}, BBox {i}, x: {x}, y: {y}, w: {w}, h: {h}')

            self.get_logger().warn(f'Received feedback device {device_id},  frame: {frame_id}, latency: {latency} us, count: {item.bboxes_rows}')
            self._feedback_count += 1

    def timer_callback(self):
        pass
        # if self._goal_handle:
            # print('Cancelling goal after 10s.')

            # _send_cancel_future = self._goal_handle.cancel_goal_async()
            # _send_cancel_future = self._action_client._cancel_goal_async(self._goal_handle)
            # _send_cancel_future.add_done_callback(self.cancel_done_callback)
    
    def cancel_done_callback(self, future):
        cancel_response: CancelGoal.Response = future.result()
        print(cancel_response)
        self._goal_handle = None
        self._send_goal_future = None
        self._feedback_count = 0

    # def fixed_image_callback(self, msg:FixedImage4K):
    #     try:
    #         # 使用 ROS 时钟计算延迟，与 C++ 保持一致，避免时钟类型不匹配
    #         current_time_sec = self.get_clock().now().nanoseconds / 1e9
    #         msg_time_sec = msg.stamp.sec + msg.stamp.nanosec / 1e9
    #         latency = current_time_sec - msg_time_sec
    #         print(f'FixedImage received, latency: {latency:.6f} seconds')
    #     except Exception as e:
    #         print(f'Error in fixed_image_callback: {e}')



def run_node(device_ids, action_name):
    rclpy.init()

    stream_demo_node = StreamDemoNode(device_ids, action_name)
    stream_demo_node.send_goal()

    try:
        rclpy.spin(stream_demo_node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        pass
    finally:
        stream_demo_node.timer_callback()
        stream_demo_node.destroy_node()
    rclpy.shutdown()


# /stream1/action_1
# /stream1/action_2
# /stream2/action_3

def main(args=None):
    run_node([25, 15], "/action/side_safe_det")

def main2(args=None):
    run_node([15], "/action/box_line_det")

def main3(args=None):
    run_node([15], "/action/cntr_corner_kpts")

if __name__ == '__main__':
    main()