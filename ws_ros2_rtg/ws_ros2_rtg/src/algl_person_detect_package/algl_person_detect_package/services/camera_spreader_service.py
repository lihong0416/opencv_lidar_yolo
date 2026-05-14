from typing import Optional
from algl_person_detect_package.services.person_service_base import PersonServiceBase
from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
import numpy as np
from loguru._logger import Logger as _Logger


class CameraSpreaderService(PersonServiceBase):
    def __init__(self, algl_config: AlglPersonDetectConfig, logger: _Logger, window_size:int = 5):
        super().__init__(algl_config, logger, window_size, False, True)

    def get_detect_area(self, device_id: int, kwargs: Optional[dict] = None) -> dict[int, np.ndarray]:
        if self.algl_config.SPREADER_CAMERA_INFO is None:
            return {}
        
        detect_config = self.algl_config.SPREADER_CAMERA_INFO.get(str(device_id), None)
        if detect_config is None:
            return {}
        
        # 堆场侧根据吊具高速度变化调整检测区域
        area_code = detect_config.get("area_code", [])
        detect_area = detect_config.get("detect_area", [])
        detect_area_segm = detect_config.get("detect_area_segm", [])
        
        if kwargs is not None:
            hoist_height = kwargs.get("hoist_height", 0)
            for threshold, area in detect_area_segm:
                if hoist_height >= threshold:
                    return {area_code: np.array(area).reshape(-1, 2)}
            return {}
        else:
            return {area_code: np.array(detect_area).reshape(-1, 2)}


    def get_filter_border_areas(self, device_id: int, kwargs: Optional[dict] = None) -> dict[float, np.ndarray]:
        return {}
    
    def get_filter_height(self, device_id: int, kwargs: Optional[dict] = None) -> dict[float, np.ndarray]:
        return {}