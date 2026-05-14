from typing import Sequence, cast
from rtg_common_package.data_objects.api_msg import RecognizeResult, ImageData

from rtg_algorithm_interfaces.msg import RecognizeResult as RosRecognizeResult, ImageData as RosImageData
from sensor_device_interfaces.msg import PlcMsg

from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import MainPkgConfig


def covert_ros_recognize_result(ros_res: RosRecognizeResult) -> RecognizeResult:
    ros_images = cast(Sequence[RosImageData], ros_res.images)
    return RecognizeResult(
        item=ros_res.item,
        state=ros_res.state,
        confident=ros_res.confident,
        result=ros_res.result,
        images=[ImageData(image=ros_image.image, datetime=ros_image.datetime) for ros_image in ros_images],
    )


def is_not_at_spreader_container_detect_area(plc_info: PlcMsg | None) -> bool:
    return plc_info is None or plc_info.trolley_pos > 1.5 or plc_info.hoist_height > 7.0

def check_trolley_on_position(plc_info: PlcMsg) -> tuple[int, bool]:
    is_on_position = False
    main_pkg_config: MainPkgConfig = get_algl_config()
    alignment_row_pos: list[float] = main_pkg_config.ALIGNMENT_ROW_POS
    trolley_pos = plc_info.trolley_pos
    nearest_index, nearest_pos = 0, 0.0

    for index, item in enumerate(alignment_row_pos):
        if abs(item - trolley_pos) < abs(nearest_pos - trolley_pos):
            nearest_index, nearest_pos = index, item

    if abs(nearest_pos - trolley_pos) < 0.05:
        is_on_position = True
        
    return nearest_index, is_on_position