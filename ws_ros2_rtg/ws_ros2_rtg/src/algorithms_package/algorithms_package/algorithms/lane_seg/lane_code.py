import cv2
import numpy as np
from PIL import Image

from deeplab import DeeplabV3

def find_lane(mask):
    # 输入二值图(mask)
    # print(mask.shape)
    histogram = np.sum(
        mask[mask.shape[0] // 2 :, :], axis=0
    )  # 取下半张图或者整张图 -- np.sum(mask[mask.shape[0] // 2 :, :], axis=0)
    midpoint = int(histogram.shape[0] // 2)

    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    # 设置向上（向前）滑动的窗口的尺寸

    window_h = 20
    window_w = 20  # 左右各 window_w ; 共2倍的window_w

    # 设置minpix pre-window ;
    minpix = 150

    # Identify the x and y positions of all nonzero pixels in the image
    nonzero = mask.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    # Current positions to be updated later for each window in nwindows
    # 左右两个车道的初始位置（window的初始横坐标）
    leftx_current = leftx_base
    rightx_current = rightx_base

    # Create empty lists to receive left and right lane pixel indices
    left_lane_inds = []
    right_lane_inds = []

    # move window left and right
    n_window = int(histogram.shape[0] // window_h)  # 计算窗口的数量 --- 向下整除

    count_l = 0
    count_r = 0

    result_left_x = []
    result_left_y = []
    result_right_x = []
    result_right_y = []

    for i in range(n_window):
        #
        win_y_low = mask.shape[0] - (i + 1) * window_h
        win_y_high = mask.shape[0] - i * window_h
        win_xleft_low = leftx_current - window_w
        win_xleft_high = leftx_current + window_w
        win_xright_low = rightx_current - window_w
        win_xright_high = rightx_current + window_w

        # Identify the nonzero pixels in x and y within the window #
        good_left_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xleft_low)
            & (nonzerox < win_xleft_high)
        ).nonzero()[0]
        good_right_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xright_low)
            & (nonzerox < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        # If you found > minpix pixels, recenter next window on their mean position
        if len(good_left_inds) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left_inds]))
        if len(good_right_inds) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right_inds]))

        if len(good_left_inds) > 0:
            count_l += 1

        if len(good_right_inds) > 0:
            count_r += 1

    # Concatenate the arrays of indices (previously was a list of lists of pixels)
    try:
        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)
    except ValueError:
        # Avoids an error if the above is not implemented fully
        pass

    # Extract left and right line pixel positions
    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]

    st = np.dstack((mask, mask, mask))
    for t in range(len(lefty)):

        cv2.circle(st, (leftx[t], lefty[t]), 2, (0, 255, 0), -1)
    for y in range(len(righty)):
        cv2.circle(st, (rightx[y], righty[y]), 2, (255, 0, 0), -1)


    if count_l < 8:
        slope_l = 0
        intercepy_l = 0

    if count_r < 8:
        slope_r = 0
        intercepy_r = 0

    x = np.array(leftx)
    y = np.array(mask.shape[0] - lefty)
    # print(len(y))
    # 使用 numpy.polyfit 函数进行线性拟合，1 表示线性
    coefficients_l = np.polyfit(x, y, 1)

    x2 = np.array(rightx)
    y2 = np.array(mask.shape[0] - righty)
    coefficients_r = np.polyfit(x2, y2, 1)

    if count_l < 10:
        coefficients_l = [0, 0]

    if count_r < 10:
        coefficients_r = [0, 0]

    return coefficients_l, coefficients_r


# 离图像中心的偏移
def compute_offset(k, b, image_width, image_height):
    x_bottom = (image_height - b) / k if k != 0 else image_width / 2
    center_x = image_width / 2
    offset = x_bottom - center_x
    return offset



if __name__ == "__main__":
    deeplab = DeeplabV3(model_path="test_weight.pth")
    # name_classes = ["background", "lane"]
    y_begin = 940
    y_end = 1440
    x_begin = 910
    x_end = 1610

    img = "D:/workspace/hkcode/lane_test/652_v/crop_img.jpg"
    frame = cv2.imread(img)
    # seg = frame[,,,]
    # C18： frame[940:1440, 700:1820],  MASK: frame_[:, 600:821] = (0, 0, 0)
    # C19:  frame[740:1440, 730:1730],  MASK: frame_[:, 270:420] = (0, 0, 0)
    # C20： frame[740:1440, 800:1610]
    # C21： frame[740:1440, 970:1770]
    frame_ = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_ = Image.fromarray(np.uint8(frame_))
    # 进行检测
    mask_ = np.array(deeplab.detect_image(frame_))
    
    mask_ = cv2.cvtColor(mask_, cv2.COLOR_RGB2GRAY)
    try:
        coefficients_l, coefficients_r = find_lane(mask_)
        angle_l = np.degrees(np.arctan(coefficients_l[0]))
        angle_r = np.degrees(np.arctan(coefficients_r[0]))
        image_height, image_width = mask_.shape
        offset_l = compute_offset(coefficients_l[0], coefficients_l[1], image_width, image_height)
        offset_r = compute_offset(coefficients_r[0], coefficients_r[1], image_width, image_height)

        print(coefficients_l, coefficients_r)
        print(angle_l, offset_l)
        print(angle_r, offset_r)
    except:
        print("except")
        pass
