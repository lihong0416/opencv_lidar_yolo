import copy

from algl_stack_land_detect_package.utils.single_position_detector import SinglePositionDetector
from loguru._logger import Logger as _Logger
from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig
from algl_stack_land_detect_package.data_base import LaserDetectResult, ContrainerStackDetectResult

class ContainerStackValidator:
    """
    用于判断堆叠精度是否符合要求
    
    """
    def __init__(self, algl_config:AlglStackLandDetectConfig, device_ids):
        self.algl_config = algl_config
        self.position_detectors: dict[int, SinglePositionDetector] = {}
        self.need_mirror_list = [41, 44]

        for id in device_ids:
            if id in [40, 43]:
                # 大车方向，编号固定的可以直接判断
                max_dist=self.algl_config.LASER_GANTRY_CONFIG.MAX_DIST
                min_x_span=self.algl_config.LASER_GANTRY_CONFIG.MIN_X_SPAN
                container_height_roi_x=self.algl_config.LASER_GANTRY_CONFIG.CONTAINER_HEIGHT_ROI_X
                container_height_roi_y=self.algl_config.LASER_GANTRY_CONFIG.CONTAINER_HEIGHT_ROI_Y
                container_height_threshold=self.algl_config.LASER_GANTRY_CONFIG.CONTAINER_HEIGHT_THRESHOLD
                roi_group = self.algl_config.LASER_GANTRY_CONFIG.ROI_GROUP
                occlusion_radius = self.algl_config.LASER_GANTRY_CONFIG.OCCLUSION_RADIUS
                occlusion_angle_sectors = self.algl_config.LASER_GANTRY_CONFIG.OCCLUSION_ANGLE_SECTORS
                occlusion_threshold = self.algl_config.LASER_GANTRY_CONFIG.OCCLUSION_THRESHOLD
                need_treatment = False
                if id == 40:
                    # 针对L6做特殊处理，箱门台阶需单独算法处理，并调整ROI_X
                    need_treatment = True
                    roi_group = copy.deepcopy(roi_group)
                    for key, roi_config in roi_group.items():
                        if len(roi_config.ROI_X) == 2:
                            roi_config.ROI_X = (roi_config.ROI_X[0] - 0.15, roi_config.ROI_X[1] - 0.1)

                singlePositionDetector = SinglePositionDetector(
                    type = 1, 
                    roi_group=roi_group,
                    max_dist=max_dist,
                    min_x_span=min_x_span,
                    container_height_roi_x=container_height_roi_x,
                    container_height_roi_y=container_height_roi_y,
                    container_height_threshold=container_height_threshold,
                    occlusion_radius = occlusion_radius,
                    occlusion_angle_sectors = occlusion_angle_sectors,
                    occlusion_threshold = occlusion_threshold,
                    need_mirror = False,
                    need_treatment = need_treatment
                )          
            else:
                max_dist=self.algl_config.LASER_TROLLEY_CONFIG.MAX_DIST
                min_x_span=self.algl_config.LASER_TROLLEY_CONFIG.MIN_X_SPAN
                container_height_roi_x=self.algl_config.LASER_TROLLEY_CONFIG.CONTAINER_HEIGHT_ROI_X
                container_height_roi_y=self.algl_config.LASER_TROLLEY_CONFIG.CONTAINER_HEIGHT_ROI_Y
                container_height_threshold=self.algl_config.LASER_TROLLEY_CONFIG.CONTAINER_HEIGHT_THRESHOLD
                roi_group = self.algl_config.LASER_TROLLEY_CONFIG.ROI_GROUP
                occlusion_radius = self.algl_config.LASER_TROLLEY_CONFIG.OCCLUSION_RADIUS
                occlusion_angle_sectors = self.algl_config.LASER_TROLLEY_CONFIG.OCCLUSION_ANGLE_SECTORS
                occlusion_threshold = self.algl_config.LASER_TROLLEY_CONFIG.OCCLUSION_THRESHOLD
                singlePositionDetector = SinglePositionDetector(
                    type = 0, 
                    roi_group=roi_group,
                    max_dist=max_dist,
                    min_x_span=min_x_span,
                    container_height_roi_x=container_height_roi_x,
                    container_height_roi_y=container_height_roi_y,
                    container_height_threshold=container_height_threshold,
                    occlusion_radius = occlusion_radius,
                    occlusion_angle_sectors = occlusion_angle_sectors,
                    occlusion_threshold = occlusion_threshold,
                    need_mirror = True if id in self.need_mirror_list else False,
                    need_treatment = False
                )
            
            self.position_detectors[id] = singlePositionDetector


    def is_valid(self, pts_dict, object_height) -> ContrainerStackDetectResult:
        '''
        检测并返回结果
        '''
        valid = True
        detect_results = {}
        for device_id, detector in self.position_detectors.items():

            if device_id not in pts_dict:
                # 没有该激光数据
                raise ValueError(f"Missing laser data for device_id {device_id}")
            
            # 只要有一个检测不通过，就返回False
            detect_result: LaserDetectResult = detector.detect(pts_dict[device_id], object_height)
            detect_results[device_id] = detect_result

            type = detect_result.type
            distance = detect_result.distance
            
            # if device_id == 40:
            #     continue  # TODO L6有误差，暂不使用

            # TODO 返回距离小于0的标识异常状态，这里先忽略
            if type == 1:
                if distance >= self.algl_config.LASER_GANTRY_CONFIG.DISTANCE_THRESHOLD:
                    valid = False
            else:
                if distance >= self.algl_config.LASER_TROLLEY_CONFIG.DISTANCE_THRESHOLD:
                    valid = False

        return ContrainerStackDetectResult(
            is_valid=valid,
            detect_results=detect_results
        )