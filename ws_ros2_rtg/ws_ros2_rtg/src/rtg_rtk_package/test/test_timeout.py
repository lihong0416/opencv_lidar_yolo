from datetime import datetime, timezone
import time
import traceback
import pynmea2
from rtg_common_package.base.rtk_base import RtkBase
from rtg_dao_package.entity_manager import RtkDao
from rtg_rtk_package.ros2.rtk_publisher import RtkPublisher


from nmea_msgs.msg import Gpgga, Gphdt, Gprmc, Gpvtg
from rclpy import node


from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
import rclpy
from rtg_rtk_package.devices.rtk_factory import RtkFactory
from rtg_dao_package.entity import RtkConfig

from sensor_device_interfaces.msg import RtkMsg
from std_msgs.msg import Header
import time
import pynmea2
from nmea_msgs.msg import Gpgga, Gprmc, Gpvtg, Gphdt
from rclpy.timer import Timer
from rtg_common_package.base.rtk_base import RtkBase
from std_msgs.msg import Header
from sensor_device_interfaces.msg import RtkMsg
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

class RtkTimeoutTester(RtkPublisher):
    def __init__(self, device: RtkBase):
        super().__init__(device)
        # m_cb_group = MutuallyExclusiveCallbackGroup()
        # self.timer: Timer = self.create_timer(
        #     timer_period_sec=self.timer_period,
        #     callback=self.timer_callback,
        #     callback_group=m_cb_group,
        # )

    def timer_callback(self):
        try:
            msg: RtkMsg = RtkMsg()
            # test_time = None
            for _ in self.nmea_type_list:
                # if test_time is not None:
                #     print(f"RTK Id:{self.device.id} 等待数据: {time.perf_counter_ns() - test_time}纳秒")
                #     test_time = None
                rtk_data: pynmea2.QuerySentence | None = self.device.read_data()
                if rtk_data is None:
                    self.logger.warn(f"RTK Id:{self.device.id} is None")
                    continue

                if isinstance(rtk_data, pynmea2.types.talker.GGA) and "GGA" in self.nmea_type_list:
                    msg.gga = Gpgga()
                    msg.gga.header = Header()
                    msg.gga.header.stamp = self.get_clock().now().to_msg()
                    msg.gga.message_id = rtk_data.sentence_type
                    msg.gga.utc_seconds = (
                        rtk_data.timestamp.hour * 3600
                        + rtk_data.timestamp.minute * 60
                        + rtk_data.timestamp.second
                        + rtk_data.timestamp.microsecond / 1e6
                    )
                    msg.gga.lat = float(rtk_data.latitude)
                    msg.gga.lon = float(rtk_data.longitude)
                    msg.gga.lat_dir = rtk_data.lat_dir
                    msg.gga.lon_dir = rtk_data.lon_dir
                    msg.gga.gps_qual = int(rtk_data.gps_qual)
                    msg.gga.num_sats = int(rtk_data.num_sats)
                    msg.gga.hdop = float(rtk_data.horizontal_dil)
                    msg.gga.alt = float(rtk_data.altitude)
                    msg.gga.altitude_units = rtk_data.altitude_units
                    msg.gga.undulation = float(rtk_data.geo_sep)
                    msg.gga.undulation_units = rtk_data.geo_sep_units
                    msg.gga.diff_age = float(rtk_data.age_gps_data if rtk_data.age_gps_data else 0)
                    msg.gga.station_id = rtk_data.ref_station_id

                elif isinstance(rtk_data, pynmea2.types.talker.RMC) and "RMC" in self.nmea_type_list:
                    msg.rmc = Gprmc()
                    msg.rmc.header = Header()
                    msg.rmc.header.stamp = self.get_clock().now().to_msg()
                    msg.rmc.message_id = rtk_data.sentence_type
                    msg.rmc.utc_seconds = (
                        rtk_data.timestamp.hour * 3600
                        + rtk_data.timestamp.minute * 60
                        + rtk_data.timestamp.second
                        + rtk_data.timestamp.microsecond / 1e6
                    )
                    msg.rmc.position_status = rtk_data.status
                    msg.rmc.lat = float(rtk_data.latitude)
                    msg.rmc.lon = float(rtk_data.longitude)
                    msg.rmc.lat_dir = rtk_data.lat_dir
                    msg.rmc.lon_dir = rtk_data.lon_dir
                    msg.rmc.speed = float(rtk_data.spd_over_grnd)
                    msg.rmc.track = float(rtk_data.true_course)
                    msg.rmc.date = rtk_data.datestamp.strftime("%d%m%y")
                    msg.rmc.mag_var = float(rtk_data.mag_variation) if rtk_data.mag_variation else 0.0
                    msg.rmc.mag_var_direction = rtk_data.mag_var_dir
                    msg.rmc.mode_indicator = rtk_data.mode_indicator
                    msg.rmc.nav_status = rtk_data.nav_status
                    dt = datetime.combine(rtk_data.datestamp, rtk_data.timestamp).replace(tzinfo=timezone.utc)
                    src_timestamp = dt.timestamp()
                    gap = int(1000 * (datetime.now().timestamp() - src_timestamp))
                    # if gap > 50:
                    print(f"RMC Timeout: {gap}")

                elif isinstance(rtk_data, pynmea2.types.talker.VTG) and "VTG" in self.nmea_type_list:
                    msg.vtg = Gpvtg()
                    msg.vtg.header = Header()
                    msg.vtg.header.stamp = self.get_clock().now().to_msg()
                    msg.vtg.message_id = rtk_data.sentence_type
                    msg.vtg.track_t = (
                        float(rtk_data.true_track) if hasattr(rtk_data, "true_track") and rtk_data.true_track else 0.0
                    )
                    msg.vtg.track_t_ref = getattr(rtk_data, "true_track_sym", "")
                    msg.vtg.track_m = (
                        float(rtk_data.mag_track) if hasattr(rtk_data, "mag_track") and rtk_data.mag_track else 0.0
                    )
                    msg.vtg.track_m_ref = getattr(rtk_data, "mag_track_sym", "")
                    msg.vtg.speed_n = (
                        float(rtk_data.spd_over_grnd_kts)
                        if hasattr(rtk_data, "spd_over_grnd_kts") and rtk_data.spd_over_grnd_kts
                        else 0.0
                    )
                    msg.vtg.speed_n_unit = getattr(rtk_data, "spd_over_grnd_kts_sym", "")
                    msg.vtg.speed_k = (
                        float(rtk_data.spd_over_grnd_kmph)
                        if hasattr(rtk_data, "spd_over_grnd_kmph") and rtk_data.spd_over_grnd_kmph
                        else 0.0
                    )
                    msg.vtg.speed_k_unit = getattr(rtk_data, "spd_over_grnd_kmph_sym", "")
                    msg.vtg.mode_indicator = getattr(rtk_data, "faa_mode", "")

                elif isinstance(rtk_data, pynmea2.types.talker.HDT) and "HDT" in self.nmea_type_list:
                    msg.hdt = Gphdt()
                    msg.hdt.header = Header()
                    msg.hdt.header.stamp = self.get_clock().now().to_msg()
                    msg.hdt.message_id = rtk_data.sentence_type
                    msg.hdt.heading = (
                        float(rtk_data.heading) if hasattr(rtk_data, "heading") and rtk_data.heading else 0.0
                    )
                    msg.hdt.rel_to = getattr(rtk_data, "hdg_true", "T")

                # test_time = time.perf_counter_ns()

            id = self.device.id
            msg.rtk_id = id
            # object_util.shallow_copy(rtk_data, msg)

            msg_header = Header()
            msg_header.stamp = self.get_clock().now().to_msg()
            msg_header.frame_id = f"rtk_frame_{id}"
            msg.header = msg_header

            self.publisher.publish(msg)
            # self.publish_count += 1
            # self.get_logger().info(
            #     message=f"RTK Id:{id} Publishing: {self.publish_count}"
            # )
            del rtk_data
            del msg
            del msg_header
        except Exception as e:
            self.logger.error(f"RTK Id:{self.device.id} 发布消息异常: {e}")


def main():
    rclpy.init()
    dao: RtkDao = RtkDao()
    config: RtkConfig = dao.get_by_id(34)
    device: RtkBase = RtkFactory.Create(config)
    logger = node.get_logger(f"rtk_node_{config.id}")
    while True:
        try:
            device.connect()
            break
        except Exception as e:
            logger.error(f"[RTK_{config.id}建立连接失败，{device.retry_timeout}秒后重试。][{e}]")
            time.sleep(device.retry_timeout)

    publisher_node = RtkTimeoutTester(device)

    executor = CustomMultiThreadedExecutor()
    executor.add_node(publisher_node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except Exception as e:
        print(f"RTK_{config.id} 节点异常退出: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        device.close()
        publisher_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
