import numpy as np


class LaserFusionManager:
    def __init__(self, fusion_threshold=1, device_ids: list=[]):
        # 每个设备需累计的点云数量
        self.fusion_threshold = fusion_threshold
        # 存储每个设备的点云缓存：key=设备id，value=点云列表
        self.device_cache = {}
        self.registered_devices = set(device_ids)

    def register_device(self, device_ids):
        """手动注册所有设备"""
        self.registered_devices.update(device_ids)

    def _default_fusion(self, points_list):
        """默认融合逻辑：满足阈值时，简单拼接所有点云"""
        if len(points_list) != self.fusion_threshold:
            raise ValueError(f"每个设备需累计{self.fusion_threshold}个点云才能融合")
        return np.concatenate(points_list, axis=0)
    
    def clear_cache(self):
        """清空所有设备的点云缓存"""
        self.device_cache = {}

    def add_point_cloud(self, device_id, points, fusion_func=None):
        """
        添加设备点云，当所有设备都累计达到阈值时，返回所有设备的融合结果字典
        :param device_id: 设备唯一标识
        :param points: 当前点云数据
        :param fusion_func: 自定义融合函数（可选）
        :return: 所有设备都达标时返回{设备id: 融合结果} 
        """
         # 忽略未注册设备
        if device_id not in self.registered_devices:
            return None

        if device_id not in self.device_cache:
            self.device_cache[device_id] = []

        # 添加新点云，若超过5个则保留最新的5个
        self.device_cache[device_id].append(points)
        if len(self.device_cache[device_id]) > self.fusion_threshold:
            self.device_cache[device_id] = self.device_cache[device_id][-self.fusion_threshold:]  # 截取最后5个

        all_ready = all(
            dev_id in self.device_cache and len(self.device_cache[dev_id]) == self.fusion_threshold
            for dev_id in self.registered_devices
        )

        if all_ready:
            # 对每个设备执行融合，生成结果字典
            fusion_result_dict = {}
            fusion_func = fusion_func or self._default_fusion
            for dev_id in self.registered_devices:
                fusion_result_dict[dev_id] = fusion_func(self.device_cache[dev_id])
            
            # 清空缓存，下一轮累计
            self.device_cache = {dev_id: [] for dev_id in self.registered_devices}
            return fusion_result_dict

        return None