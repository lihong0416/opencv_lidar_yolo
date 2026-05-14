import numpy as np

class YawDriftCorrector:
    def __init__(self, alpha=0.95, static_threshold=0.18):
        """
        :param alpha: 互补滤波系数(0.96表示信任陀螺仪)
        :param static_threshold: 静态检测阈值（角速度和加速度的绝对值需小于此值）
        """
        self.alpha = alpha
        self.static_threshold = static_threshold
        self.yaw_deg = 0.0  # 初始Yaw角度
        self.gyro_bias_z = 0.0  # 陀螺仪Z轴零偏（需校准）

    def update(self,yaw_deg,zrate_deg_s, xacc_g, yacc_g, zacc_g, dt):
        """
        更新Yaw角并修正漂移
        :param zrate_deg_s: Z轴角速度（度/秒）
        :param xacc_g, yacc_g, zacc_g: 三轴加速度（g）
        :param dt: 采样时间（秒）
        :return: 修正后的Yaw角度（度）
        """
        # 1. 扣除陀螺仪零偏
        zrate_corrected = zrate_deg_s - self.gyro_bias_z
        self.yaw_deg=yaw_deg

        # 2. 静态检测（如果IMU静止，则抑制漂移）
        is_static = (
            abs(zrate_deg_s) < self.static_threshold and
            abs(xacc_g) < self.static_threshold and
            abs(yacc_g) < self.static_threshold and
            abs(zacc_g + 1.0) < self.static_threshold  # 重力修正（Z轴应为-1g）
        )
        

        # if is_static:
            # 3. 陀螺仪积分Yaw        
            # 4. 静态时强制重置Yaw漂移（假设Yaw不变）
        self.yaw_deg -= 10.0*zrate_corrected * dt
            #self.yaw_deg = self.yaw_deg*self.alpha # 衰减漂移

        return self.yaw_deg


