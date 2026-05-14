# 节点类型定义
NODE_TYPES = {
    'hardware': '硬件节点',
    'standard': '标准节点'
}

# 硬件节点配置（写死节点名称列表）
HARDWARE_NODES = [
    '/rtg_imu_publisher_33',
    '/rtg_plc_node_35',
    '/pavo2_pcd2_node_40',
    '/pavo2_pcd2_node_41',
    '/pavo2_pcd2_node_42',
    '/pavo2_pcd2_node_43',
    '/pavo2_pcd2_node_44',
    '/pavo2_pcd2_node_45',
    '/livox_driver1_publisher',
    '/livox_driver2_publisher',
]

# 主控节点配置
MAIN_CONTROL_NODES = [
    {
        'name': '/rtg_vi_node',
        'display_name': '感知节点',
        'variants': [],
        'sub_nodes': [
        ]
    },
    {
        'name': '/rtg_ct_node',
        'display_name': '控制节点',
        'variants': [],
        'sub_nodes': [
        ]
    }
]

# 数据服务节点配置（需要单独按钮展示的节点）
DATA_SERVICE_NODES = [
    '/data_sync',
    '/cpp_stream_center_package',
]

# 算法节点配置（列表形式，默认收起）
ALGORITHM_NODES = [
    '/test_gantry_pos',
    '/algl_20ft_side_safe_node',
    '/algl_40ft_side_safe_node',
    '/algl_board_smash_check_node',
    '/algl_gantry_collision_detect_node',
    '/algl_person_detect_node',
    '/algl_person_detect_spreader_node',
    '/algl_spreader_collision_detect_node',
    '/algl_spreader_position_node',
    '/algl_stack_land_detect_node',
    '/algl_stack_land_laser_detect_node',
    '/algl_stack_scan_with_sync_data',
    '/algl_truck_detect_node',
    '/algl_truck_ocr_package',
]

# 磁盘监控配置
# 配置需要监控的磁盘列表
# 格式: {'display_name': '显示名称', 'device': '设备路径'}
DISK_MONITOR_CONFIG = [
    {
        'display_name': '系统盘',
        'device': '/dev/sda2'
    },
    {
        'display_name': '数据盘',
        'device': '/dev/sdb'
    }
]

# 监控配置
MONITORING_CONFIG = {
    'update_interval': 5.0,
    'status_check_timeout': 10.0,
    'enable_detailed_logs': True
}

# 配置对象
class MonitorConfig:
    def __init__(self):
        self.HARDWARE_NODES = HARDWARE_NODES
        self.MAIN_CONTROL_NODES = MAIN_CONTROL_NODES
        self.DATA_SERVICE_NODES = DATA_SERVICE_NODES
        self.ALGORITHM_NODES = ALGORITHM_NODES
        self.MONITORING_CONFIG = MONITORING_CONFIG
        self.NODE_TYPES = NODE_TYPES
        self.DISK_MONITOR_CONFIG = DISK_MONITOR_CONFIG

config = MonitorConfig()
