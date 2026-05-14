import numpy as np

class RectFitter:
    def __init__(self, spreader_20_flag, spreader_40_flag, output_height):
        self.output_height = output_height
        self.RATIO_PIXEL = 0.1 / 31.9375

        self.FIXED_LU_CAMERA = np.array([943, 556])
        self.FIXED_LD_CAMERA = np.array([958, 562]) 
        self.FIXED_RU_CAMERA = np.array([977, 555])
        self.FIXED_RD_CAMERA = np.array([955, 523])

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
        self.CONTAINER_HEIGHT = 2.9

    def height_transform(self, input_point, input_height, output_height):
        delta_1 = input_point - self.CAMERA_CENTER
        delta_2 = delta_1 / (self.FOCAL+input_height) * (output_height + self.FOCAL)
        return delta_2 + self.CAMERA_CENTER

    def pixel_to_word(self, p1_camera, p2_camera, p1_physical, h):
        delta = p2_camera - p1_camera
        delta *= self.RATIO_PIXEL / 3.51 * h
        return delta + p1_physical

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

        # Substitude the missing points with fixed point
        lu = lu if len(lu) else FIXED_LU_CAMERA
        ld = ld if len(ld) else FIXED_LD_CAMERA
        ru = ru if len(ru) else FIXED_RU_CAMERA
        rd = rd if len(rd) else FIXED_RD_CAMERA


        # convert the camera scale to the physical world scale
        lu = self.pixel_to_word(FIXED_LU_CAMERA, lu, self.FIXED_LU_PHY, self.output_height) 
        ld = self.pixel_to_word(FIXED_LD_CAMERA, ld, self.FIXED_LD_PHY, self.output_height) 
        ru = self.pixel_to_word(FIXED_RU_CAMERA, ru, self.FIXED_RU_PHY, self.output_height) 
        rd = self.pixel_to_word(FIXED_RD_CAMERA, rd, self.FIXED_RD_PHY, self.output_height)
        
        xc = (lu[0] + ld[0] + ru[0] + rd[0]) / 4.
        yc = (lu[1] + ld[1] + ru[1] + rd[1]) / 4.
        A = (ru[0] - ld[0]) / 2.
        B = (ru[1] - ld[1]) / 2.
        C = (rd[0] - lu[0]) / 2.
        D = (lu[1] - rd[1]) / 2.
        theta = (np.arctan(B / A) - np.arctan(D / C)) / 2
        print(np.sqrt(A**2+B**2), np.sqrt(C**2+D**2), np.sqrt(self.w**2+self.l**2)/2)
        return xc, yc, theta