from datetime import datetime
from multiprocessing import Queue
import os
import time
from typing import Any
from algl_person_detect_package.data import DetectWorkerContext
from algl_person_detect_package.process.detect_worker_base import DetectWorkerBase
from algl_person_detect_package.process.model_pool import ModelPool
import cv2
import numpy as np
from algl_person_detect_package.data import PersonDetectInputData, PersonDetectOutputData
from algl_person_detect_package.utils.enum import PersonDetectStatus
from algl_person_detect_package.utils.detect_helper import draw_detect_area, draw_person_detect_box
from algorithms_package.algorithms.sort.sort import Sort
from cv_bridge import CvBridge

class SpreaderDetectWorker(DetectWorkerBase):
    """吊具侧人员检测Worker线程，主要用于人员检测和静止检测等功能"""
    def __init__(self, detector_model_pool: ModelPool, cls_model_pool: ModelPool | None, context: DetectWorkerContext):
        super().__init__()
        self.detector_model_pool: Any = detector_model_pool
        # 暂时屏蔽分类模型池（允许为 None）
        self.cls_model_pool: Any = cls_model_pool

        self.context: DetectWorkerContext = context
        self.input_queue: Queue = context.input_queue
        self.output_queue: Queue = context.output_queue
        self.worker_id: int = context.worker_id
        self.camera_id: str = context.camera_id

        self.cv_br: CvBridge = CvBridge()
        # SORT跟踪器
        self.sort_tracker: Sort = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
        
        # 静止检测开关 - 可以通过环境变量或配置文件控制
        self.enable_static_detection = True  # 是否启用静止检测

        self.debug_save_dir = "/home/dnt/ws_ros2_rtg/debug_img_save/person_detect_spreader"
        self.enable_debug_save = True  # 是否启用Debug图片保存

    def run(self):
        """
        启动进程
        """
        try:
            sleep_seconds = 0.01

            while True:
                try:
                    try:
                        item = self.input_queue.get(timeout=sleep_seconds)
                    except:
                        continue

                    process_result: Any = self._obj_process(item)

                    # 追求及时性：队列容量为1，直接替换最新数据
                    if self.output_queue.qsize() > 0:
                        try:
                            self.output_queue.get_nowait()  # 清空旧数据
                        except Exception as e:
                            break

                    self.output_queue.put(process_result, timeout=sleep_seconds)
                except Exception as e:
                    # print(f"吊具侧人员检测Worker处理数据异常: {e}")
                    # print(str(traceback.format_exc()))
                    pass
                finally:
                    time.sleep(sleep_seconds)
                    continue
        except Exception as e:
            print(f"吊具侧人员检测Worker线程异常退出: {e}")
            raise e
        
    def _obj_process(
        self, input_data: PersonDetectInputData
    ) -> PersonDetectOutputData:
        """
        目标后处理函数
        """
        image = input_data.image
        area_code = input_data.area_code
        detect_area = input_data.detect_area
        detector_model: Any = None
        cls_model: Any = None
        
         # 调用检测模型，用完之后归还模型
        try:
            detector_model = self.detector_model_pool.get_model()
            detect_boxes = self.get_detect_boxes(detector_model, image)
        finally:
            if detector_model is not None:
                self.detector_model_pool.release_model(detector_model)

        # 没有检测到目标，no_result=True
        if detect_boxes is None or len(detect_boxes) == 0:
            # 仅调试时使用，用于需要即使没有检测结果也绘制检测区域
            # # 绘制检测区域边界
            # draw_detect_area(input_data.camera_id, image, detect_area, False, False)

            # # 保存Debug图片，一般用作调试时使用
            # if self.enable_debug_save:
            #     self._save_debug_image(image,self.camera_id)
                
            return PersonDetectOutputData(
                camera_id=input_data.camera_id,
                area_code=input_data.area_code,
                has_object=False,
                has_person=False,
                confidence=0,
                no_result=True,
                capture_time=time.time(),
                flow_id=f"unknown_{int(time.time() * 1000)}",
            )

        # 存储真实人员信息列表（暂时屏蔽分类模型和追踪，直接使用检测结果）
        real_persons = []
        save_person_img = False     # 保存检测到人的图片
        for idx, detect_box in enumerate(detect_boxes):
            # 暂时屏蔽追踪：使用检测框索引作为 track_id（用于兼容现有代码）
            track_id = idx  # 使用索引代替真实的 track_id
            class_id = int(detect_box.class_id)
            det_name = detector_model.names[class_id]
            x1, y1, x2, y2 = map(int, detect_box.box)

            # 只处理person类别（class_id == 0），过滤掉traffic_cones和other
            # det_list = ['person', 'traffic_cones', 'other']，所以person的class_id是0
            if class_id != 0:  # 不是person类别，跳过
                # # 仍然绘制检测框（用于debug），但不添加到上报列表
                # draw_person_detect_box(image, det_name, float(detect_box.confidence), detect_box, PersonDetectStatus.STATIC, 0.0, 0.0)
                continue

            # 暂时屏蔽分类模型：直接认为所有检测框都是人员
            # 使用检测置信度作为分类置信度
            has_person = True  # 直接认为检测到的人员都是真人
            class_name = "person"  # 默认类别名称
            cls_score = float(detect_box.confidence)  # 使用检测置信度

            if has_person:
                save_person_img = True
                # 计算检测框中心点
                xo = int((x1 + x2) / 2)
                yo = int((y1 + y2) / 2)
                current_pos = (xo, yo)

                # 暂时屏蔽静止检测：直接认为所有检测到的人员都是有效的
                is_static = False  # 直接设为非静止
                avg_movement, total_distance = 0.0, 0.0
                person_detect_status: PersonDetectStatus = PersonDetectStatus.INTERNAL

                # 判断是否在检测区域内, measureDist 是否计算点到多边形最近边界的带符号距离
                dist = cv2.pointPolygonTest(
                    detect_area, (xo, yo), measureDist=True
                )

                if dist >= 0:
                    # 暂时屏蔽追踪和静止检测：直接添加到真实人员列表
                    person_detect_status = PersonDetectStatus.INTERNAL
                    real_persons.append(
                        (area_code, track_id, class_name, cls_score, (x1, y1, x2, y2))
                    )
                
                # 无论是否在区域内，都绘制检测框（用于debug存图）
                # 注意：由于屏蔽了追踪和分类，部分信息可能缺失，但debug存图仍能正常工作
                draw_person_detect_box(image, class_name, cls_score, detect_box, person_detect_status, avg_movement, total_distance)

        # 绘制检测区域边界
        is_draw_invasion_zones = False
        draw_detect_area(input_data.camera_id, image, detect_area, len(real_persons) > 0, is_draw_invasion_zones)
        
        if self.enable_debug_save:
            if save_person_img:
                # 保存分类模型检测为人的图片
                self._save_det_cls_res(image, self.camera_id)
            if len(real_persons) > 0:
                # 检测区域内有移动的人，存图
                self._save_final_res(image, self.camera_id)

        has_object = False  # 是否有物体
        has_person = False  # 是否有人
        confidence = 0.0
        processed_img = image
        flow_id = f"unknown_{int(time.time() * 1000)}"

        if len(real_persons) > 0:
            has_object = True  # 是否有物体
            has_person = True  # 是否有人
            confidence = max([p[3] for p in real_persons])  # 置信度取最大值

        return PersonDetectOutputData(
            camera_id=input_data.camera_id,
            area_code=area_code,
            has_object=has_object,
            has_person=has_person,
            confidence=confidence,
            no_result=False,
            capture_time=time.time(),
            processed_img=processed_img, 
            flow_id=flow_id,
        )

    def _save_det_cls_res(self, image, camera_id):
        # 获取当前日期作为目录名
        current_date = datetime.now().strftime("%Y-%m-%d")
        # 创建保存目录
        save_dir = (
            # f"{self.debug_save_dir}/det_cls_res/{current_date}/{camera_id}"
            f"{self.debug_save_dir}/det_cls_res"
        )
        os.makedirs(save_dir, exist_ok=True)
        # 将时间戳转换为可读的时间格式（精确到秒）
        enter_datetime = datetime.fromtimestamp(time.time())
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")
        # img_path = os.path.join(save_dir, f"{time_str}.jpg")
        img_path = os.path.join(save_dir, f"{camera_id}_det_cls_res.jpg")
        cv2.imwrite(img_path, image)
    
    def _save_final_res(self, img, camera_id):
        # 获取当前日期作为目录名
        current_date = datetime.now().strftime("%Y-%m-%d")
        # 创建保存目录
        save_dir = (
            # f"{self.debug_save_dir}/{current_date}/{camera_id}"
            f"{self.debug_save_dir}/final_res"
        )
        os.makedirs(save_dir, exist_ok=True)
        # 将时间戳转换为可读的时间格式（精确到秒）
        enter_datetime = datetime.fromtimestamp(time.time())
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")
        # img_path = os.path.join(save_dir, f"{time_str}.jpg")
        img_path = os.path.join(save_dir, f"{camera_id}_final_res.jpg")
        cv2.imwrite(img_path, img)

    def _save_debug_image(self, img, camera_id):
        """
        保存Debug图片
        Args:
            img: 处理后的图像
            camera_id: 相机ID
        Returns:
        """
        # 获取当前日期作为目录名
        current_date = datetime.now().strftime("%Y-%m-%d")

        # 创建保存目录
        save_dir = (
            # f"{self.debug_save_dir}/{current_date}/{camera_id}"
            f"{self.debug_save_dir}/draw_area"
        )
        os.makedirs(save_dir, exist_ok=True)

        # 将时间戳转换为可读的时间格式（精确到秒）
        enter_datetime = datetime.fromtimestamp(time.time())
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")
        # img_path = os.path.join(save_dir, f"{time_str}.jpg")
        img_path = os.path.join(save_dir, f"{camera_id}_draw_area.jpg")

        cv2.imwrite(img_path, img)