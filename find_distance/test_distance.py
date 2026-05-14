# -*- coding: utf-8 -*-
import cv2
import os

# =========================
# 1. 配置区：你只需要改这里
# =========================

IMAGE_PATH = r"D:\zhenjue_pro\find_distance\img_v3_0210r_57d16788-d040-488d-9c7f-d02fefe7d63g.jpg"   # 改成你的图片路径

# 参考边界模式：
# "left"  : 以左边界为基准
# "right" : 以右边界为基准
BASE_MODE = "left"

# 是否按屏幕缩小显示（只影响显示，不影响实际计算）
AUTO_FIT_SCREEN = True
MAX_DISPLAY_WIDTH = 1600
MAX_DISPLAY_HEIGHT = 900


def compute_distance(x, y, img_w, img_h):
    """
    你把拟合公式改在这里即可。
    当前默认给了一个示例：
    - BASE_MODE = "left"  时，用 x 拟合
    - BASE_MODE = "right" 时，用距离右边界的像素拟合

    你也可以改成：
    - 用 y 拟合
    - 用二次/三次多项式
    - 或自己任何形式
    """

    px_from_left = x
    px_from_right = (img_w - 1) - x

    if BASE_MODE == "left":
        px = px_from_left

        # ===== 示例公式（你自己改）=====
        # distance = a * px * px + b * px + c
        a = 3.180713955921042e-12
        b = -4.376907435225968e-09
        c = -8.769731409162894e-08
        d = 0.006377065813089708
        e = 0.06604593877479292
        distance = a * px * px * px * px + b * px * px * px + c * px * px + d * px + e

    elif BASE_MODE == "right":
        px = px_from_right

        # ===== 示例公式（你自己改）=====
        a = 7.705752315161e-06
        b = -7.300158696774e-03
        c = 3.477533663718e+00
        distance = a * px * px + b * px + c

    else:
        raise ValueError("BASE_MODE 只能是 'left' 或 'right'")

    return distance, px_from_left, px_from_right


# =========================
# 2. 显示缩放辅助
# =========================
def calc_display_scale(w, h, max_w, max_h):
    scale_w = max_w / w
    scale_h = max_h / h
    scale = min(scale_w, scale_h, 1.0)  # 只缩小，不放大
    return scale


# =========================
# 3. 鼠标回调
# =========================
class ClickDistanceTester:
    def __init__(self, image):
        self.original = image
        self.image_h, self.image_w = image.shape[:2]

        if AUTO_FIT_SCREEN:
            self.scale = calc_display_scale(
                self.image_w, self.image_h,
                MAX_DISPLAY_WIDTH, MAX_DISPLAY_HEIGHT
            )
        else:
            self.scale = 1.0

        self.display_w = int(self.image_w * self.scale)
        self.display_h = int(self.image_h * self.scale)

        if self.scale != 1.0:
            self.display_base = cv2.resize(
                self.original, (self.display_w, self.display_h),
                interpolation=cv2.INTER_AREA
            )
        else:
            self.display_base = self.original.copy()

        self.display_img = self.display_base.copy()

    def refresh_display(self):
        self.display_img = self.display_base.copy()

    def draw_click(self, x_orig, y_orig, distance):
        x_disp = int(round(x_orig * self.scale))
        y_disp = int(round(y_orig * self.scale))

        cv2.circle(self.display_img, (x_disp, y_disp), 6, (0, 0, 255), -1)
        cv2.putText(
            self.display_img,
            f"({x_orig}, {y_orig})  dis={distance:.3f}",
            (x_disp + 10, max(y_disp - 10, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # 显示坐标 -> 原图坐标
            x_orig = int(round(x / self.scale))
            y_orig = int(round(y / self.scale))

            x_orig = max(0, min(x_orig, self.image_w - 1))
            y_orig = max(0, min(y_orig, self.image_h - 1))

            distance, px_from_left, px_from_right = compute_distance(
                x_orig, y_orig, self.image_w, self.image_h
            )

            print("=" * 60)
            print(f"点击原图坐标: x={x_orig}, y={y_orig}")
            print(f"图像尺寸: w={self.image_w}, h={self.image_h}")
            print(f"距离左边界像素:  {px_from_left}")
            print(f"距离右边界像素: {px_from_right}")
            print(f"BASE_MODE: {BASE_MODE}")
            print(f"计算距离: {distance:.6f}")

            self.refresh_display()
            self.draw_click(x_orig, y_orig, distance)


# =========================
# 4. 主函数
# =========================
def main():
    if not os.path.isfile(IMAGE_PATH):
        print(f"图片不存在: {IMAGE_PATH}")
        return

    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print(f"图片读取失败: {IMAGE_PATH}")
        return

    tester = ClickDistanceTester(image)

    win_name = "Click Distance Tester"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.imshow(win_name, tester.display_img)
    cv2.setMouseCallback(win_name, tester.mouse_callback)

    print("说明：")
    print("1. 鼠标左键点击图片任意位置，终端会打印距离")
    print("2. 按 r 键清空当前标记")
    print("3. 按 q 或 ESC 退出")
    print(f"当前图片尺寸: {tester.image_w} x {tester.image_h}")
    print(f"当前显示尺寸: {tester.display_w} x {tester.display_h}")
    print(f"当前 BASE_MODE: {BASE_MODE}")

    while True:
        cv2.imshow(win_name, tester.display_img)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord('r'):
            tester.refresh_display()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()