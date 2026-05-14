import copy
from enum import Enum
import time

class object_device_type(Enum):
    CAMERA = 1
    LIDAR = 2

class obj_info:
    def __init__(self, area_code, device_type: object_device_type | None = None):
        self.device_id: str | None = None
        '''  传感器编号 '''
        self.device_type: object_device_type | None = device_type
        """  传感器类型 """
        self.img = None
        ''' 结果对应图片 '''
        self.img_res = None
        ''' 结果图片 '''
        self.pcd = None
        ''' 点云数据 '''
        self.pcd_res = None
        ''' 点云结果（图片）  '''
        self.object_type = ''
        ''' 物体类型 '''
        self.position_x = 0.0
        ''' 物体目标位置 x （小车方向）'''
        self.position_y = 0.0
        ''' 物体目标位置y （大车方向） '''
        self.confidence = 0.0
        ''' 检测结果置信度 '''
        self.in_zone1 = False
        ''' 在减速区 '''
        self.in_zone2 = False
        ''' 在停止区 '''
        self.area_code = area_code
        ''' 区域编号 '''
        self.has_object = False
        ''' 是否检测到物体 '''
        self.has_person = False
        ''' 是否检测到有人 '''
        self.last_object_distance = 9999.0
        ''' 上一次物体距离 '''
        self.object_distance = 9999.0
        ''' 当前物体距离 '''
        self.object_distance_camera = 9999.0
        """ 相机测距结果（融合消息中赋值） """
        self.object_distance_lidar = 9999.0
        """ 激光雷达测距结果（融合消息中赋值） """
        self.pcd_info = None
        ''' 点云信息 '''
        self.device_code_lst = []
        ''' 设备列表 '''
        self.refresh_cnt = 0
        ''' 信号保持次数 '''
        

    def refresh(self, ):
        self.img = None
        self.img_res = None
        self.pcd = None
        self.pcd_res = None
        self.object_type = ''
        self.position_x = 0.0
        self.position_y = 0.0
        self.confidence = 0.0
        self.in_zone1 = False
        self.in_zone2 = False     
        self.has_object = False
        self.has_person = False
        self.last_object_distance = copy.deepcopy(self.object_distance)
        self.object_distance = 9999.0
        self.pcd_info = None
        self.device_code_lst = []
