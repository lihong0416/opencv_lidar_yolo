import json
import numpy as np
import math

GANTRY_WIDTH = 18 # 小车方向
GANTRY_LENGTH = 13 # 大车方向
DIAGONAL_LINE_LENGTH = math.hypot(GANTRY_WIDTH, GANTRY_LENGTH) # RTG对角线长度


class KalmanFilter:
    def __init__(self, F, H, Q, R, P, x0, B=None):
        """
        初始化卡尔曼滤波器
        :param F: 状态转移矩阵
        :param H: 观测矩阵
        :param Q: 过程噪声协方差
        :param R: 观测噪声协方差
        :param P: 初始协方差矩阵
        :param x0: 初始状态估计
        :param B: 控制矩阵（可选）
        """
        self.F = F
        self.H = H
        self.Q = Q
        self.R = R
        self.P = P
        self.x = x0
        self.B = B if B is not None else np.zeros((F.shape[0], 1))

    def predict(self, u=None):
        """
        预测步骤
        """
        # print('f', self.F.shape, 'b', self.B.shape, 'x', self.x.shape)
        if u is None:
            u = np.zeros((self.B.shape[1], 1)).reshape(-1, 1)
        self.x = self.F @ self.x + self.B @ u
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        """
        更新步骤
        """
        y = z - self.H @ self.x                          # 计算残差
        S = self.H @ self.P @ self.H.T + self.R          # 残差协方差
        K = self.P @ self.H.T @ np.linalg.inv(S)         # 卡尔曼增益
        self.x = self.x + K @ y                          # 更新状态估计
        I = np.eye(self.F.shape[0])
        self.P = (I - K @ self.H) @ self.P               # 更新协方差估计
        return self.x
    
    
    def predict_and_update(self, z, u=None):
        """
        一步预测并更新
        :param z: 当前观测值（列向量）
        :param u: 控制输入（列向量，可选）
        :return: 更新后的状态估计
        """
        self.predict(u)
        return self.update(z)


class YardMap:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            self.map = json.load(f)

    def get_info_by_id(self, id):
        """
        根据ID获取对应的stack信息
        :param id: stack ID
        :return: 包含stack信息的字典
        """
        if id in self.map:
            return self.map[id]
        else:
            raise ValueError(f"Stack ID {id} not found in the map.")
        
    def get_info_by_name_and_type(self, stack_name, stack_type = 40):
        # 生成id
        if stack_type == 20:
            add_num = 2
        elif stack_type == 40:
            add_num = 4
        elif stack_type == 45:
            add_num = 5
        else:
            raise ValueError(f"stack_type {stack_type} is not supported. Supported types are 20, 40, and 45.")
        id_key = f"{stack_name}{add_num}"
        return self.get_info_by_id(id_key)
    
    def get_nearest_stack(self, pos, stack_type=None):
        """
        获取距离pos最近的stack的位置和数据，可指定stack_type
        :param pos: 当前位置（float）
        :param stack_type: 指定类型（int），如20、40、45，若为None则不筛选
        :return: (最近stack的位置, stack数据dict, stack_id)
        """
        min_dist = float('inf')
        nearest_stack_data = None
        nearest_stack_pos = None
        nearest_stack_id = None
        for stack_id, data in self.map.items():
            if stack_type is not None and data.get("stack_type") != stack_type:
                continue
            stack_pos = data.get("stack_pos", None)
            if stack_pos is not None:
                dist = abs(stack_pos - pos)
                if dist < min_dist:
                    min_dist = dist
                    nearest_stack_data = data
                    nearest_stack_pos = stack_pos
                    nearest_stack_id = stack_id
        return nearest_stack_pos, nearest_stack_data, nearest_stack_id
    

def cal_vis_info(gantry_deviation, gantry_angle):
    '''
    计算可视化用到的信息
    '''
    # int32 on_position_distance_1
    # int32 on_position_distance_2
    # int32 gantry_left_deviation
    # int32 gantry_right_deviation
    # print(gantry_deviation)
    # print(gantry_angle)
    
    

    on_position_distance_1 =  0.5*GANTRY_WIDTH*math.sin(gantry_angle)  # 动力房侧到贝位中心偏差
    on_position_distance_2 = -0.5*GANTRY_WIDTH*math.sin(gantry_angle) # 电气房侧到贝位中心偏差
    gantry_left_deviation = gantry_deviation + 0.5*GANTRY_LENGTH*math.sin(gantry_angle) # 大车左侧到贝位置中心距离
    gantry_right_deviation = gantry_deviation - 0.5*GANTRY_LENGTH*math.sin(gantry_angle)# 大车右侧到贝位置中心距离
    
    # gantry_angle_rad = math.radians(gantry_angle)  # 角度转弧度
    # sin_value = math.sin(gantry_angle_rad)  # 计算 sin
    # gantry_left_deviation = GANTRY_WIDTH/2 - DIAGONAL_LINE_LENGTH * math.cos(math.atan(GANTRY_LENGTH/GANTRY_WIDTH) + gantry_angle_rad) + gantry_deviation
    # gantry_right_deviation = GANTRY_WIDTH/2 - DIAGONAL_LINE_LENGTH * math.cos(math.atan(GANTRY_LENGTH/GANTRY_WIDTH) - gantry_angle_rad) + gantry_deviation
    # on_position_distance_1 =  sin_value * (GANTRY_WIDTH/2) # 动力房侧到贝位中心偏差
    # on_position_distance_2 = - sin_value * (GANTRY_WIDTH/2)# 电气房侧到贝位中心偏差

    return int(gantry_left_deviation*1000), int(gantry_right_deviation*1000), int(on_position_distance_1*1000), int(on_position_distance_2*1000)
