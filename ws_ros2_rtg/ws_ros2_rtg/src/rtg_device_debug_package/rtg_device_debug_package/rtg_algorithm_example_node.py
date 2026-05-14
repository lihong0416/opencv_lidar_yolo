from datetime import date
from threading import Thread
import cv2
import os
from py_common_package.utils import object_util
from rtg_common_package.base.imu_base import ImuData
from rtg_common_package.lidar_utils import pc2_to_pcd
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import rclpy
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeBase
from sensor_device_interfaces.msg import CameraMsg
from sensor_msgs.msg import PointCloud2
from builtin_interfaces.msg import Time
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_msgs.msg import Imu
import open3d as o3d
from rclpy.executors import MultiThreadedExecutor

class RtgAlgExampleSubscriber(AlgorithmServiceNodeBase):

    def __init__(self) -> None:
        # home_dir = os.path.expanduser('~')
        home_dir = "/media/dnt/7f104c94-aca6-47a5-8158-4588d9c6abc61"
        self.file_save_base_path = f"{home_dir}/rtg_saved_data"
        self.camera_save_path = f"{self.file_save_base_path}/camera"
        self.lidar_save_path = f"{self.file_save_base_path}/lidar"
        self.imu_save_path = f"{self.file_save_base_path}/imu"
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(1))

    def _camera_callback(self, msg: CameraMsg):
        try:
            np = self.cv_br.imgmsg_to_cv2(msg.frame, "bgr8")
            save_path = self._create_save_path(self.camera_save_path, str(msg.camera_id), msg.header.stamp, "png")
            Thread(target=cv2.imwrite, args=(save_path, np)).start()
        except Exception as e:
            self.logger.error(f"Failed to process camera{msg.camera_id} message: {e}")

    def _lidar_callback(self, msg: PointCloud2, id: int):
        try:
            pcd = pc2_to_pcd(msg)
            save_path = self._create_save_path(self.lidar_save_path, str(id), msg.header.stamp, "pcd")
            Thread(target=o3d.io.write_point_cloud, args=(save_path, pcd, "auto", False, True)).start()
        except Exception as e:
            self.logger.error(f"Failed to save Lidar{id} message to PCD: {e}")


    def _sync_callback(self, *msgs):
        pass

    def _laser_callback(self, msg):
        raise NotImplementedError

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        try:
            imu_data = None
            if isinstance(msg, ImuMsg):
                imu_data = ImuData()
                object_util.shallow_copy(msg, imu_data)
                imu_data.timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
                # self.logger.info(
                #     f"imu_{msg.imu_id}_subscriber listened: [{self._formatStamp(msg.header.stamp)}][{msg}]"
                # )
            if isinstance(msg, Imu):
                imu_data = str(msg)

            save_path = self._create_save_path(self.imu_save_path, str(id), msg.header.stamp, "txt", "imu_data")
            with open(save_path, 'a', encoding='utf-8') as f:
                f.write(f'[{self._formatStamp(msg.header.stamp)}][{imu_data}]\n')
        except Exception as e:
            self.logger.error(f"Failed to process IMU message: {e}")

    def _rtk_callback(self, msg):
        pass
    
    def _plc_callback(self, msg: PlcMsg):
        pass

    def _create_save_path(self, base_path: str, id: str, stamp: Time, suffixes: str, name=None) -> str:
        today_save_path = f"{base_path}/{date.today().strftime('%Y-%m-%d')}/{id}"
        if not os.path.exists(today_save_path):
            os.makedirs(today_save_path, exist_ok=True)
        filename = name if name else self._formatStamp(stamp)
        save_path = f"{today_save_path}/{filename}.{suffixes}"
        return save_path


def run_subscriber(args=None):
    rclpy.init(args=args)

    rtg_alg_example_subscriber = RtgAlgExampleSubscriber()
    executor = MultiThreadedExecutor()
    executor.add_node(rtg_alg_example_subscriber)
    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    finally:
        rtg_alg_example_subscriber.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
