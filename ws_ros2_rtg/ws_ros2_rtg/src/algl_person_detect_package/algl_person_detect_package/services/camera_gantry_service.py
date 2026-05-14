from typing import Optional
import numpy as np

from algl_person_detect_package.services.person_service_base import PersonServiceBase
from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
from loguru._logger import Logger as _Logger


class CameraGantryService(PersonServiceBase):
    def __init__(self, algl_config: AlglPersonDetectConfig, logger: _Logger, window_size:int = 5):
        super().__init__(algl_config, logger, window_size, False, False)

    def get_detect_area(self, device_id: int, kwargs: Optional[dict] = None) -> dict[int, np.ndarray]:
        if self.algl_config.GANTRY_CAMERA_INFO is None:
            return {}
        
        detect_config = self.algl_config.GANTRY_CAMERA_INFO.get(str(device_id), None)
        if detect_config is None:
            return {}
        
        area_code_list = detect_config.get("area_code", [])
        detect_area_list = detect_config.get("detect_area", [])
        if area_code_list and detect_area_list and len(area_code_list) == len(detect_area_list):
            return {area_code: np.array(detect_area).reshape(-1, 2) for area_code, detect_area in zip(area_code_list, detect_area_list)}
        else:
            return {}
    
    def get_filter_border_areas(self, device_id: int, kwargs: Optional[dict] = None) -> dict[float, np.ndarray]:
        if self.algl_config.BORDER_EREAS_FILTER is None:
            return {}

        filter_border_erease_config = self.algl_config.BORDER_EREAS_FILTER.get(str(device_id), None)
        if filter_border_erease_config is None:
            return {}

        return filter_border_erease_config
    
    def get_filter_height(self, device_id: int, kwargs: Optional[dict] = None) -> dict[float, np.ndarray]:
        if self.algl_config.BORDER_HEIGHT_FILTER is None:
            return {}

        filter_height_config = self.algl_config.BORDER_HEIGHT_FILTER.get(str(device_id), None)
        if filter_height_config is None:
            return {}

        return filter_height_config