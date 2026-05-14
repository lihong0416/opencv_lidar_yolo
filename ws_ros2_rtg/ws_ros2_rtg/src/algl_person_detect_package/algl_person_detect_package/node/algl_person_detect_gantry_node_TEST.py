# 获取配置
from datetime import datetime
from itertools import chain, groupby
import os
import time
from typing import Optional
from algl_person_detect_package.data import DetectWorkerContext
import numpy as np
from algl_person_detect_package.data import PersonGantryDetectInputData
from algl_person_detect_package.data import PersonGantryDetectAreaOutputData
from algl_person_detect_package.process.image_service import ImageService
from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_common_package.base.camera_base import FrameStruct
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_algorithm_interfaces.msg import SafetyDetectMsg, SafetyResObj, ImageData

from sensor_device_interfaces.msg._camera_msg import CameraMsg
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from sensor_msgs.msg import Imu, PointCloud2

from rclpy.publisher import Publisher
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Header

class PersonDetectGantryNode(AlgorithmServiceNodeWithExceptionReporter[AlglPersonDetectConfig]):
    def __init__(self, worker_contexts: list[DetectWorkerContext]):
        self.worker_contexts = worker_contexts
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        device_list = self.alg_dao.get_by_id(4)
        super().__init__(device_list)

        # 从配置获取相机信息
        self.gantry_camera_info = self.ALGL_CONFIG.GANTRY_CAMERA_INFO
        self.overhead_cameras = self.ALGL_CONFIG.OVERHEAD_CAMERAS
        self.invasion_config = self.ALGL_CONFIG.INVASION_CONFIG
        self.draw_config = self.ALGL_CONFIG.DRAW_CONFIG

        # 图像保存配置
        self.save_root = "/data/rtg_pic"  # 图像保存根目录
        self.enable_person_image_save = True  # 是否保存检测到人员的图像
        self.image_detection_cache = {}  # 按区域存储最后检测到人的结果

        # 图片保存服务
        self.image_service: ImageService = ImageService()
        
        # 人员检测状态管理，主要用于判断无人状态
        self.last_person_detection_time = {}  # 记录最后检测到人的时间 {area_code: timestamp}
        self.no_person_threshold = 3.0  # 多久没有检测到人员后，认为无人（秒）（离开检测区）

        # 无结果复位配置，用于在没有检测到结果时，发送复位消息
        self.max_no_result_reset_count = 5  # 最大复位发送次数
        self.no_result_reset_count = {} # 发送复位次数 {area_code: count}
        self.no_result_latest_reset_time=  {}  # 上次发送复位消息的时间戳，{area_code: timestamp}
        self.no_result_reset_interval = 10.0  # 连续无结果时，复位消息发送间隔（秒）

        self.person_detect_publisher: Publisher = self.create_publisher(
            msg_type=SafetyDetectMsg,
            topic="/algl/SafetyDetectMsg",
            qos_profile=qos_profile_sensor_data,
        )

        self.timer = self.create_timer(
            timer_period_sec=0.04,  # 降低频率，减少系统负载
            callback=self._timer_callback,
        )

        self.image_service.start()

    def _timer_callback(self):
        try:
            # 从各个Worker上下文收集检测结果
            # FIXME：返回的结果包含以下几种情况
            # 1. 任一检测区域正常检测到人员【上报有人】
            # 2. 所有检测区域正常检测到无人，但相机视野中有人【上报无人】
            # 3. 所有检测区域内无人，且相机视野中无人【上报复位】
            detect_data_list = []
            for worker_context in self.worker_contexts:
                try:
                    detect_data = worker_context.output_queue.get_nowait()

                    detect_data_list.append(detect_data)
                except:
                    continue

            if len(detect_data_list) == 0:
                return

            # 检测所有相机均是否有检测结果，没有结果需要发送重置消息
            has_detect_result = any(
                detect_data
                for detect_data in detect_data_list
                if detect_data.area_data is not None and len(detect_data.area_data) > 0
            )

            if not has_detect_result:
                # 发送重置消息逻辑
                all_area_code = self.get_all_area_codes()
                for area_code in all_area_code:
                    self.send_reset_message(area_code)
                self.logger.debug("所有相机均无检测结果")
                return

            # 将所有相机的区域检测结果汇总，并按区域代码进行分组
            area_data_list = list(chain.from_iterable(d.area_data for d in detect_data_list if d.area_data is not None))
            area_data_group = groupby(area_data_list, key=lambda x: x.area_code)

            # 1. 任何一个区域，只要有检测到人员，则认为该区域有人员
            # 2. 任何一个区域，从有人到无人，必须持续一段时间后（阈值参数），才认为无人，避免误报
            for area_code, area_group in area_data_group:
                area_group_list = list(area_group)
                has_person = any(data.has_person for data in area_group_list)
                confidence = max(data.confidence for data in area_group_list) if has_person else 0.0
                cam_code_lst = set([data.camera_id for data in area_group_list if data.has_person])
                current_time = time.time()

                if has_person:
                    self.last_person_detection_time[area_code] = current_time

                    has_person_data = [data for data in area_group_list if data.has_person]
                
                    # 保存检测到人员的图像
                    image_path_list = self.save_person_image(True, has_person_data)

                    # 发送检测到人消息，同一个区域多个相机识别到人时，只取一个图像即可
                    self.send_detect_message(
                        area_code=area_code,
                        confidence=confidence,
                        cam_code_lst=cam_code_lst,
                        has_person=has_person,
                        save_image_list= [image_path_list[0]] if len(image_path_list) > 0 else [],
                    )
                    
                    # 检测到人时重置该区域的无结果复位计数
                    if area_code in self.no_result_reset_count:
                        del self.no_result_reset_count[area_code]

                    self.logger.warning(f"区域{area_code}检测到人员，置信度{confidence:.2f}，相机列表{cam_code_lst}")
                else:                 
                    # self.logger.info(f"区域{area_code}当前无人，等待确认无人状态")
                    
                    image_path_list = []
                    # 发送无人员消息，但不立即发送，等待超过阈值才认为是无人
                    if self.can_send_no_person_message(current_time, area_code):    
                        # 保存无人图像
                        no_person_data = self.image_detection_cache.get(area_code, None)
                        if no_person_data is not None:
                            image_path_list = self.save_person_image(False, no_person_data)
                            del self.image_detection_cache[area_code]

                        self.send_detect_message(
                            area_code=area_code,
                            confidence=0.0,
                            cam_code_lst=[],
                            has_person=False,
                            save_image_list= [image_path_list[0]] if len(image_path_list) > 0 else [],
                        )

                        self.logger.info(f"区域{area_code}无人状态已确认，发送无人状态消息")
                    else:
                        # 缓存无人时的图像数据
                        self.image_detection_cache[area_code] = area_group_list

                # 刷新无结果复位时间戳
                self.no_result_latest_reset_time[area_code] = time.time()

            # Debug 信息打印，暂不删除
            # for detect_data in detect_data_list:
            #     span = detect_data.capture_time - detect_data.src_capture_time
            #     span2 = detect_data.capture_time - detect_data.rev_capture_time
            #     print("camera_id:", detect_data.camera_id, "span:", span, "，span2:", span2)
            # 处理完成
        except Exception as e:
            self.logger.error(f"定时器回调处理失败: {e}")
            pass
        finally:
            pass

    def send_reset_message(self, area_code):
        """发送区域重置消息"""
        # 没有任何结果，检查无结果复位逻辑
        # 重启时检测不到结果就会执行到此代码，发送复位消息防止消息丢失导致警告无法消除
        current_time = time.time()
        if self.can_send_reset_message(current_time, area_code):
            self.logger.info(f"检测到区域{area_code}没有任何结果，发送复位消息")

            self.send_detect_message(
                area_code=area_code,
                confidence=0.0,
                cam_code_lst=[],
                has_person=False,
                save_image_list=[],
            )
            self.no_result_reset_count[area_code] += 1
            self.no_result_latest_reset_time[area_code] = current_time

    def send_detect_message(
        self,
        area_code,
        confidence,
        cam_code_lst,
        has_person: bool,
        save_image_list: list,
    ):
        """发送检测结果消息"""
        # 构建消息
        info_msg = SafetyResObj()
        info_msg.confidence = confidence
        info_msg.in_zone1 = False
        info_msg.in_zone2 = False
        info_msg.object_type = "person"
        info_msg.position_x = 0.0
        info_msg.position_y = 0.0

        msg = SafetyDetectMsg()
        msg.area_code = area_code
        msg.cam_code_list = cam_code_lst
        msg.has_object = has_person  # 只要有人员即为有物体
        msg.has_person = has_person

        msg.object_distance = 9999.0
        msg.object_list = [info_msg]

        # 添加图像数据
        msg.images = []
        for img_info in save_image_list:
            img_data = ImageData()
            img_data.image = img_info["image"]
            img_data.datetime = img_info["datetime"]
            msg.images.append(img_data)

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = "person_detect_spreader_frame"
        msg.header = msg_header

        # 发布消息
        self.person_detect_publisher.publish(msg)

    def can_send_no_person_message(self, current_time, area_code: int) -> bool:
        """
        判断当前是否可以发送无人消息，需要等待超过阈值时间（防止模型部分帧漏检时误报）
        param current_time: 当前时间戳
        param area_code: 区域代码
        return: bool
        """

        # 发送无人员消息，但不立即发送，等待超过阈值才认为是无人，且小于最大发送次数
        if area_code in self.last_person_detection_time:
            time_since_last_detection = current_time - self.last_person_detection_time[area_code]      
            if time_since_last_detection >= self.no_person_threshold:
                return True
            else:
                return False
        else:
            # 从未进入过检测区，不发送无人消息
            return False
    
    def can_send_reset_message(self, current_time, area_code: int) -> bool:
        """
        判断当前是否可以发送重置消息
        param area_code: 区域代码
        return: bool
        """     
        # 避免和无人员消息冲突，在无人员阈值时间内不发送重置消息
        if area_code in self.last_person_detection_time:
            time_since_last_detection = current_time - self.last_person_detection_time[area_code]
            if time_since_last_detection <= self.no_person_threshold:
                return False
        
        # 需要满足复位间隔时间
        if area_code in self.no_result_latest_reset_time:
            time_since_last_reset = current_time - self.no_result_latest_reset_time[area_code]
            if time_since_last_reset <= self.no_result_reset_interval:
                return False

        if area_code not in self.no_result_reset_count:
            self.no_result_reset_count[area_code] = 0

        # 需要满足小于最大复位发送次数
        if self.no_result_reset_count[area_code] < self.max_no_result_reset_count:
            return True
        
        return False

    def save_person_image(self, is_enter_image, detect_data_list: list[PersonGantryDetectAreaOutputData]):
        """保存检测到人员进入和离开的图像，并返回相对路径和时间戳"""
        if not self.enable_person_image_save:
            return []
        
        # 保存图片逻辑
        image_path_list = []
        for data in detect_data_list:
            if data.processed_img is not None:
                try:
                    current_timestamp = int(time.time() * 1000)
                    image_path = self._get_image_save_path(
                        img=data.processed_img,
                        camera_id=data.camera_id,
                        area_code=data.area_code,
                        enter_timestamp=current_timestamp,
                        is_enter_image=is_enter_image,
                    )
                    
                    # 同步保存图片，确保图片写入后再返回路径
                    self.image_service.save_image_sync(path=image_path, image=data.processed_img)
                    
                    # 消息中使用相对于 /data/rtg_pic 的相对路径
                    relative_path = image_path.replace(f"{self.save_root}/", "")
                    image_path_list.append({
                        "image": relative_path,
                        "datetime": current_timestamp
                    })
                except Exception as e:
                    self.logger.error(f"保存进入图像失败: {e}")
        return image_path_list

    def _get_image_save_path(
        self, img, camera_id, area_code, enter_timestamp, is_enter_image=False
    ):
        """
        获取本地保存路径
        Args:
            img: 处理后的图像
            camera_id: 相机ID
            area_code: 区域代码
            enter_timestamp: 进入事件的时间戳（进入图和离开图都使用这个时间戳）
            is_enter_image: 是否为进入图像（True=进入图，False=离开图）
        Returns:
            img_path: 图片路径
        """
        # 获取当前日期作为目录名
        current_date = datetime.now().strftime("%Y-%m-%d")

        # 创建保存目录
        save_dir = f"{self.save_root}/{current_date}/algl_person_detect_package/{camera_id}"

        # 将时间戳转换为可读的时间格式（精确到秒）
        enter_datetime = datetime.fromtimestamp(enter_timestamp / 1000)
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")

        # 根据图像类型选择文件名
        if is_enter_image:
            # 进入图像：使用可读时间格式命名
            img_path = os.path.join(save_dir, f"{time_str}.jpg")
        else:
            # 离开图像：使用可读时间格式命名
            img_path = os.path.join(save_dir, f"{time_str}_leave.jpg")

        return img_path

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None:
                self.logger.debug(f"相机{camera_id}未获取到图像帧，跳过处理")
                return

            worker_context = self.get_worker_context(str(camera_id))

            if worker_context is None:
                self.logger.debug(f"未找到相机{camera_id}对应的Worker上下文,跳过处理")
                return

            # 获取相机信息
            try:
                area_codes, detect_areas = self.get_camera_info(str(camera_id))
            except ValueError as e:
                self.logger.error(f"获取相机{camera_id}配置信息失败: {e}")
                return  # 跳过处理

            # 检查区域代码是否有效
            if len(area_codes) == 0:
                return

            # 获取图像数据
            image_data = frame.frame
            # 使用FrameStruct自带的时间戳，如果没有则使用当前时间
            capture_time = frame.timestamp.timestamp()

            queue_data = PersonGantryDetectInputData(
                camera_id=str(camera_id),
                image=image_data,
                area_codes=area_codes,
                detect_areas=detect_areas,
                capture_time=time.time(),  # 添加拍摄时间戳
            )

            try:
                # 优化：避免get_nowait()反序列化大图像的开销
                # 如果队列满，说明Worker正在处理，直接跳过新数据（Worker会很快处理完）
                # 如果队列不满，直接放入新数据
                if hasattr(worker_context.input_queue, 'full') and worker_context.input_queue.full():
                    # 队列满，Worker正在处理，跳过新数据避免阻塞
                    self.logger.debug(f"相机{camera_id}输入队列已满，Worker正在处理，跳过当前帧")
                else:
                    # 队列不满，尝试放入新数据
                    try:
                        worker_context.input_queue.put_nowait(queue_data)
                    except:
                        # put_nowait失败，说明队列在检查后变满了，跳过
                        self.logger.debug(f"相机{camera_id}输入队列在放入时已满，跳过当前帧")
            except Exception as e:
                self.logger.debug(f"相机{camera_id}队列操作异常: {e}")
        except Exception as e:
            self.logger.error(f"处理相机{camera_id}回调消息失败: {e}")

    def _plc_callback(self, msg: PlcMsg):
        pass

    def get_worker_context(self, camera_id: str) -> Optional[DetectWorkerContext]:
        """根据相机ID获取对应的Worker上下文"""
        if self.worker_contexts is not None:
            return next(
                (context for context in self.worker_contexts if context.camera_id == camera_id),
                None,
            )
        return None

        # 获取相机对应的区域编号、检测区域 - 使用配置文件

    def get_camera_info(self, camera_id: str) -> tuple[list[int], list[np.ndarray]]:
        """获取相机信息，使用配置系统"""
        # 从堆场相机配置获取
        if self.gantry_camera_info and camera_id in self.gantry_camera_info:
            camera_info = self.gantry_camera_info[camera_id]
            area_codes = camera_info["area_code"]
            detect_areas = camera_info["detect_area"]
            line_points = camera_info.get("line_points", [])

            np_detect_areas = [np.array(area, dtype=np.int32).reshape(-1, 2) for area in detect_areas]
            return area_codes, np_detect_areas
        else:
            raise ValueError(f"Camera {camera_id} not found in any camera info configuration")

    def get_all_area_codes(self) -> list[int]:
        """获取所有检测区域编号"""
        all_area_codes = set()

        if self.gantry_camera_info:
            for camera_info in self.gantry_camera_info.values():
                area_codes = camera_info.get("area_code", [])
                all_area_codes.update(area_codes)
                
        return list(all_area_codes)

    def _camera_callback(self, msg: CameraMsg):
        raise NotImplementedError

    def _lidar_callback(self, msg: PointCloud2, lidar_id: int):
        raise NotImplementedError

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        raise NotImplementedError

    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError

    def destroy_node(self):
        """节点销毁时清理资源"""
        self.image_detection_cache.clear()
        self.image_service.stop()
        super().destroy_node()
