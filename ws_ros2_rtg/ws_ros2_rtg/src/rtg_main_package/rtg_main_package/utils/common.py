from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import MainPkgConfig


COMMon_MAIN_CONFIG: MainPkgConfig = get_algl_config()
    
def find_closest_row_no(trolley_pos):
    """
    根据小车位置，找到最接近的排位置及其索引
    """
    standard_list = COMMon_MAIN_CONFIG.STANDAR_ROW_POS
    differences = [abs(num - trolley_pos) for num in standard_list] 
    min_index = differences.index(min(differences))  

    closest_val = standard_list[min_index]
    return closest_val, min_index