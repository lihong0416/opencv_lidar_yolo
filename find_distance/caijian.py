import cv2

# ====== 输入输出路径 ======
image_path = r"D:\zhenjue_pro\find_distance\655_C20.jpg"          # 原图路径
save_path = r"D:\zhenjue_pro\find_distance"        # 裁剪后保存路径

# ====== 四个点 ======
pts = [
    (250, 0),
    (250, 1440),
    (1950, 1440),
    (1950, 0)
]

# 读取图片
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"读取图片失败: {image_path}")

# 提取 x / y 范围
xs = [p[0] for p in pts]
ys = [p[1] for p in pts]

x_min, x_max = min(xs), max(xs)
y_min, y_max = min(ys), max(ys)

# 裁剪
cropped = img[y_min:y_max, x_min:x_max]

# 保存
cv2.imwrite(save_path, cropped)

print(f"裁剪完成，保存到: {save_path}")
print(f"裁剪区域: x={x_min}:{x_max}, y={y_min}:{y_max}")
print(f"裁剪后尺寸: {cropped.shape[1]} x {cropped.shape[0]}")