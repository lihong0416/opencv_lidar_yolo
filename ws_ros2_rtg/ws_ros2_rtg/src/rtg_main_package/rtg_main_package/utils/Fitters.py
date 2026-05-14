import numpy as np
import os
from abc import abstractmethod
from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import FitterConfig, ControllerConfig, MainPkgConfig

class Fitter:
    def __init__(self, spreader_20_flag, spreader_40_flag, output_height):
        self.output_height = output_height
        self.RATIO_PIXEL = 0.1 / 31.9375
        
        # 获取当前设备的配置
        try:
            config:MainPkgConfig = get_algl_config()
            fitter_config = config.FITTER_CONFIG
            
            # 根据spreader类型选择配置
            if spreader_20_flag:
                device_config = fitter_config.SPREADER_20_CONFIG
            else:
                device_config = fitter_config.SPREADER_40_CONFIG
            
            # 应用配置
            self.FIXED_LU_CAMERA = np.array(device_config['FIXED_LU_CAMERA'])
            self.FIXED_LD_CAMERA = np.array(device_config['FIXED_LD_CAMERA'])
            self.FIXED_RU_CAMERA = np.array(device_config['FIXED_RU_CAMERA'])
            self.FIXED_RD_CAMERA = np.array(device_config['FIXED_RD_CAMERA'])
            self.CONTAINER_HEIGHT = device_config['CONTAINER_HEIGHT']
            
        except Exception as e:
            # 如果配置加载失败，使用默认的653配置
            print(f"Warning: Failed to load config, using default 653 config. Error: {e}")
            if spreader_20_flag:
                self.FIXED_LU_CAMERA = np.array([946, 561])
                self.FIXED_LD_CAMERA = np.array([962, 479]) 
                self.FIXED_RU_CAMERA = np.array([977, 557])
                self.FIXED_RD_CAMERA = np.array([965, 559])
                self.CONTAINER_HEIGHT = 2.6 
            else:
                self.FIXED_LU_CAMERA = np.array([939, 560])
                self.FIXED_LD_CAMERA = np.array([955, 487]) 
                self.FIXED_RU_CAMERA = np.array([990, 555])
                self.FIXED_RD_CAMERA = np.array([980, 566])
                self.CONTAINER_HEIGHT = 2.9

        self.w = 2.438
        if spreader_20_flag:
            self.l = 6.058
        elif spreader_40_flag:
            self.l = 12.192
        else:
            self.l = 13.716

        self.FIXED_LU_PHY = np.array([-self.l/2, self.w/2])
        self.FIXED_LD_PHY = np.array([-self.l/2, -self.w/2])
        self.FIXED_RU_PHY = np.array([self.l/2, self.w/2])
        self.FIXED_RD_PHY = np.array([self.l/2, -self.w/2])

        CAMERA_CENTER_X = (1920-1) / 2.
        CAMERA_CENTER_Y = (1080-1) / 2.
        self.CAMERA_CENTER = np.array([CAMERA_CENTER_X, CAMERA_CENTER_Y])

        self.FOCAL = 0.003
        self.WAIT_HEIGHT = 0.6

    def height_transform(self, input_point, input_height, output_height):
        delta_1 = input_point - self.CAMERA_CENTER
        delta_2 = delta_1 / (self.FOCAL+input_height) * (output_height + self.FOCAL)
        return delta_2 + self.CAMERA_CENTER

    def pixel_to_word(self, p1_camera, p2_camera, p1_physical, h):
        delta = p2_camera - p1_camera
        delta *= self.RATIO_PIXEL / (3.51) * (h)
        return delta + p1_physical

    @abstractmethod
    def fit(self, lu, ld, ru, rd):
        pass

class RectFitter(Fitter):
    def fit(self, lu, ld, ru, rd):
        # project the fixed reference point to the target height
        FIXED_LU_CAMERA = self.height_transform(
            self.FIXED_LU_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL, 
            self.output_height+self.FOCAL
            )
        FIXED_LD_CAMERA = self.height_transform(
            self.FIXED_LD_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL, 
            self.output_height+self.FOCAL
            )
        FIXED_RU_CAMERA = self.height_transform(
            self.FIXED_RU_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL,
            self.output_height+self.FOCAL
            )
        FIXED_RD_CAMERA = self.height_transform(
            self.FIXED_RD_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL, 
            self.output_height+self.FOCAL
            )

        # convert the camera scale to the physical world scale
        lu = self.pixel_to_word(FIXED_LU_CAMERA, lu, self.FIXED_LU_PHY, self.output_height) if len(lu) else np.array([])
        ld = self.pixel_to_word(FIXED_LD_CAMERA, ld, self.FIXED_LD_PHY, self.output_height) if len(ld) else np.array([])
        ru = self.pixel_to_word(FIXED_RU_CAMERA, ru, self.FIXED_RU_PHY, self.output_height) if len(ru) else np.array([])
        rd = self.pixel_to_word(FIXED_RD_CAMERA, rd, self.FIXED_RD_PHY, self.output_height) if len(rd) else np.array([])
        
        if len(lu) + len(ld) + len(ru) + len(rd) >= 6:
            if len(lu) == 0:
                lu = ld+ru-rd
            elif len(ld) == 0:
                ld = lu+rd-ru
            elif len(ru) == 0:
                ru = lu+rd-ld
            elif len(rd) == 0:
                rd = ld+ru-lu
        else:
            lu = self.FIXED_LU_PHY if len(lu) == 0 else lu
            ld = self.FIXED_LD_PHY if len(ld) == 0 else ld
            ru = self.FIXED_RU_PHY if len(ru) == 0 else ru
            rd = self.FIXED_RD_PHY if len(rd) == 0 else rd


        # rectanglur fitting with least square multiply
        xc = (lu[0] + ld[0] + ru[0] + rd[0]) / 4.
        yc = (lu[1] + ld[1] + ru[1] + rd[1]) / 4.
        A = (ru[0] - ld[0]) / 2.
        B = (ru[1] - ld[1]) / 2.
        C = (rd[0] - lu[0]) / 2.
        D = (lu[1] - rd[1]) / 2.
        theta = (np.arctan(B / A) - np.arctan(D / C)) / 2

        return xc, yc, theta

    def cal_line_ratio(self, lu, ld, ru, rd):
        """ 箱角点在箱角线范围内 left_yratio过大对应需要右旋 right_yratio过大对应需要左旋 """
        left_yratio, right_yratio = 1.0, 1.0

        if len(lu) + len(ld) + len(ru) + len(rd) >= 8:
            left_yratio *= abs(self.FIXED_LU_CAMERA[1] - lu[1]) / abs(self.FIXED_LD_CAMERA[1] - ld[1]) 
            right_yratio *= abs(self.FIXED_RU_CAMERA[1] - ru[1]) / abs(self.FIXED_RD_CAMERA[1] - rd[1]) 

        return left_yratio, right_yratio
   

class LineFitter(Fitter):
    def fit(self, lu, ld, ru, rd):
        # project the fixed reference point to the target height
        FIXED_LU_CAMERA = self.height_transform(
            self.FIXED_LU_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL, 
            self.output_height+self.FOCAL
            )
        FIXED_LD_CAMERA = self.height_transform(
            self.FIXED_LD_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL, 
            self.output_height+self.FOCAL
            )
        FIXED_RU_CAMERA = self.height_transform(
            self.FIXED_RU_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL,
            self.output_height+self.FOCAL
            )
        FIXED_RD_CAMERA = self.height_transform(
            self.FIXED_RD_CAMERA, self.CONTAINER_HEIGHT+self.FOCAL, 
            self.output_height+self.FOCAL
            )

        # convert the camera scale to the physical world scale
        lu = self.pixel_to_word(FIXED_LU_CAMERA, lu, self.FIXED_LU_PHY, self.output_height) if len(lu) else np.array([])
        ld = self.pixel_to_word(FIXED_LD_CAMERA, ld, self.FIXED_LD_PHY, self.output_height) if len(ld) else np.array([])
        ru = self.pixel_to_word(FIXED_RU_CAMERA, ru, self.FIXED_RU_PHY, self.output_height) if len(ru) else np.array([])
        rd = self.pixel_to_word(FIXED_RD_CAMERA, rd, self.FIXED_RD_PHY, self.output_height) if len(rd) else np.array([])

        if (len(lu) + len(ru) < len(ld) + len(rd)) and (len(ld) != 0) and (len(rd) != 0):
            ld = self.FIXED_LD_PHY if len(ld) == 0 else ld
            rd = self.FIXED_RD_PHY if len(rd) == 0 else rd
            xc = (ld[0]+rd[0]) / 2.
            yc = (ld[1]+rd[1]) / 2. + self.w/2
            theta = np.arctan((rd[1]-ld[1])/(rd[0]-ld[0]))
        else:
            lu = self.FIXED_LU_PHY if len(lu) == 0 else lu
            ru = self.FIXED_RU_PHY if len(ru) == 0 else ru
            xc = (lu[0]+ru[0]) / 2.
            yc = (lu[1]+ru[1]) / 2. - self.w/2
            theta = np.arctan((ru[1]-lu[1])/(ru[0]-lu[0]))

        return xc, yc, theta
        