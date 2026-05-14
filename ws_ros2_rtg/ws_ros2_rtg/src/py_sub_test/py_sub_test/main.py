import csv
from datetime import date, datetime
import os
from threading import Thread
import time
from builtin_interfaces.msg import Time
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from rtg_common_package.lidar_utils import pc2_to_pcd
from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
from sensor_msgs.msg import PointCloud2
from rclpy.qos import qos_profile_sensor_data
import open3d as o3d
from rtg_algorithm_interfaces.msg import GantryPosMsg, SpreaderPosMsg

qos_profile_sensor_data.depth = 1


class MinimalSubscriber(Node):

    def __init__(self):
        super().__init__("minimal_subscriber")

        # cb_group = MutuallyExclusiveCallbackGroup()
        # self.subscription = self.create_subscription(
        #     msg_type=PointCloud2,
        #     topic="livox/lidar_3GGDJ9T00100371",
        #     callback=self.listener_callback,
        #     callback_group=cb_group,
        #     qos_profile=qos_profile_sensor_data,
        # )
        self.st = time.perf_counter()


        cb_group = MutuallyExclusiveCallbackGroup()
        self.spreader_pos_subscription = self.create_subscription(
            msg_type=SpreaderPosMsg,
            topic="/algl/SpreaderPosMsg",
            callback=self.spreader_pos_callback,
            callback_group=cb_group,
            qos_profile=qos_profile_sensor_data,
        )

        home_dir = os.path.expanduser("~")
        self.file_save_base_path = f"{home_dir}/ws_ros2_rtg/rtg_saved_data"

        self.start_time = datetime.now()
        self.cached_gantry_positions = []
        print("测试开始")

    def listener_callback(self, msg: PointCloud2):
        nt = time.perf_counter()
        stamp = msg.header.stamp
        print(
            f"timeout: {(time.time() - (stamp.sec + stamp.nanosec / 1e9)):.3f} interval: {(nt - self.st):.3f}"
        )
        self.st = nt
        try:
            pcd = pc2_to_pcd(msg)
            # save_path = self._create_save_path(self.file_save_base_path, str(id), msg.header.stamp, "pcd")
            # Thread(target=o3d.io.write_point_cloud, args=(save_path, pcd, "auto", False, True)).start()
        except Exception as e:
            print(e)

    def spreader_pos_callback(self, msg: SpreaderPosMsg):
        self.cached_gantry_positions.append([
            msg.header.stamp.sec,
            f"{msg.spreader_x:.6f}",
            f"{msg.spreader_y:.6f}",
            f"{msg.spreader_z:.6f}"
        ])
        header = ['timestamp', 'x', 'y', 'z'] # CSV表头

        if len(self.cached_gantry_positions) >= 5:
            self.append_to_csv(self.cached_gantry_positions, self.file_save_base_path, header)
            self.cached_gantry_positions.clear()

    def _formatStamp(self, stamp: Time) -> str:
        total_seconds = stamp.sec + stamp.nanosec / 1e9
        dt = datetime.fromtimestamp(total_seconds)
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    
    def append_to_csv(self, data_list, base_dir, header=None):
        date_str =  self.start_time.strftime("%Y%m%d")  # 日期文件夹名（如20251202）
        time_str =  self.start_time.strftime("%H_%M_%S")  # CSV文件名（如14_30_25）

        date_dir = os.path.join(base_dir, date_str)
        os.makedirs(date_dir, exist_ok=True)  # exist_ok=True避免文件夹已存在报错

        csv_file_path = os.path.join(date_dir, f"{time_str}_spreader_pos.csv")

        file_exists = os.path.exists(csv_file_path)

        with open(csv_file_path, "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            
            if not file_exists and header is not None:
                writer.writerow(header)

            if isinstance(data_list[0], list):  # 多条数据（二维列表）
                writer.writerows(data_list)
            else:  # 单条数据（一维列表）
                writer.writerow(data_list)

        print(f"数据已写入: {csv_file_path}")
        return csv_file_path


def main(args=None):
    rclpy.init(args=args)
    executor = CustomMultiThreadedExecutor(num_threads=16)
    minimal_subscriber = MinimalSubscriber()
    executor.add_node(minimal_subscriber)
    try:
        executor.spin()
    except:
        minimal_subscriber.destroy_node()
        if rclpy.ok:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
