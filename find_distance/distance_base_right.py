import cv2
import json
import numpy as np
import matplotlib.pyplot as plt


# =========================
# 1. 配置区
# =========================

IMAGE_PATH = r"D:\zhenjue_pro\find_distance\654_C18_55.jpeg"   # 改成你的图片路径
SAVE_JSON = "calibration_result_654_C18.json"

# 真实距离（单位：米）
# 顺序必须和你点击点的顺序一一对应
REAL_DISTANCES = [
    1.5, 2.7, 6, 9, 13, 16
]

# 自动尝试拟合的最高阶数
MAX_DEGREE = 5


# =========================
# 2. 全局变量
# =========================
clicked_points = []   # 保存点击的像素点 (x, y)


# =========================
# 3. 数学工具函数
# =========================
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return np.mean(np.abs(y_true - y_pred))


def pixel_to_distance(px_value, coeffs):
    """输入 px，输出真实距离"""
    return float(np.polyval(coeffs, px_value))


def coeffs_to_formula(coeffs):
    """
    将 polyfit 系数转换成公式字符串
    例如：a*px**3 + b*px**2 + c*px + d
    """
    degree = len(coeffs) - 1
    terms = []
    for i, c in enumerate(coeffs):
        power = degree - i
        if power > 1:
            terms.append(f"({c:.12e}) * px**{power}")
        elif power == 1:
            terms.append(f"({c:.12e}) * px")
        else:
            terms.append(f"({c:.12e})")
    return " + ".join(terms)


def loocv_rmse(px, dist, degree):
    """
    留一交叉验证 RMSE
    用于自动选择更稳的多项式阶数
    """
    px = np.asarray(px, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)

    n = len(px)
    preds = []
    gts = []

    for i in range(n):
        train_x = np.delete(px, i)
        train_y = np.delete(dist, i)

        if len(train_x) <= degree:
            return np.inf

        coeffs = np.polyfit(train_x, train_y, degree)
        pred = np.polyval(coeffs, px[i])

        preds.append(pred)
        gts.append(dist[i])

    return rmse(gts, preds)


def fit_best_polynomial(px, dist, max_degree=5):
    """
    自动尝试 1~max_degree 阶多项式，按 LOOCV RMSE 选最优阶数
    """
    px = np.asarray(px, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)

    max_degree = min(max_degree, len(px) - 1)
    best_degree = None
    best_cv_rmse = np.inf
    all_results = []

    for degree in range(1, max_degree + 1):
        cv_err = loocv_rmse(px, dist, degree)
        coeffs = np.polyfit(px, dist, degree)
        train_pred = np.polyval(coeffs, px)

        train_rmse = rmse(dist, train_pred)
        train_mae = mae(dist, train_pred)

        result = {
            "degree": degree,
            "cv_rmse": float(cv_err),
            "train_rmse": float(train_rmse),
            "train_mae": float(train_mae),
            "coeffs": coeffs.tolist()
        }
        all_results.append(result)

        print(
            f"阶数={degree} | "
            f"LOOCV_RMSE={cv_err:.6f} | "
            f"Train_RMSE={train_rmse:.6f} | "
            f"Train_MAE={train_mae:.6f}"
        )

        if cv_err < best_cv_rmse:
            best_cv_rmse = cv_err
            best_degree = degree

    best_coeffs = np.polyfit(px, dist, best_degree)
    return best_degree, best_coeffs, all_results


# =========================
# 4. 可视化函数
# =========================
def draw_fit_curve(px, dist, coeffs, degree):
    px = np.asarray(px, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)

    xs = np.linspace(px.min(), px.max(), 500)
    ys = np.polyval(coeffs, xs)

    plt.figure(figsize=(10, 6))
    plt.scatter(px, dist, s=60, label="Calibration Points")
    plt.plot(xs, ys, linewidth=2, label=f"Best Polynomial (degree={degree})")
    plt.xlabel("Pixel distance from RIGHT border (px)")
    plt.ylabel("Real Distance (m)")
    plt.title("Pixel-to-Distance Calibration (Right Border Reference)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# =========================
# 5. 鼠标点击回调函数
# =========================
def mouse_callback(event, x, y, flags, param):
    global clicked_points

    img_show = param["img_show"]

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) >= len(REAL_DISTANCES):
            print("标定点数量已经够了，不需要再点击。")
            return

        clicked_points.append((x, y))
        idx = len(clicked_points) - 1
        dist = REAL_DISTANCES[idx]

        img_h, img_w = img_show.shape[:2]
        px_from_right = (img_w - 1) - x

        # 画点
        cv2.circle(img_show, (x, y), 6, (0, 0, 255), -1)

        # 画参考竖线（当前点到最右边）
        cv2.line(img_show, (x, y), (img_w - 1, y), (0, 255, 255), 1)

        # 标注文字
        text = f"{idx}: dist={dist}m, px={px_from_right}"
        cv2.putText(
            img_show,
            text,
            (max(5, x - 180), max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        print(f"[{idx}] 点击点 (x={x}, y={y}) -> px={px_from_right}, dist={dist} m")


# =========================
# 6. 主函数
# =========================
def main():
    global clicked_points

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"图片读取失败：{IMAGE_PATH}")

    img_show = img.copy()
    img_h, img_w = img.shape[:2]

    # 画最右边参考竖线
    cv2.line(img_show, (img_w - 1, 0), (img_w - 1, img_h - 1), (255, 0, 0), 3)
    cv2.putText(
        img_show,
        "RIGHT BORDER REFERENCE (px=0)",
        (max(10, img_w - 420), 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    print("=" * 70)
    print("请按 REAL_DISTANCES 的顺序，依次点击标定点。")
    print("当前基准线：图片最右边竖直线（px=0）")
    print("建议统一点击：雪糕筒底部中心 / 与地面接触中心")
    print("按键说明：")
    print("  q -> 完成点击并开始拟合")
    print("  r -> 清空重来")
    print("=" * 70)

    cv2.namedWindow("Calibration_Right_Reference", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(
        "Calibration_Right_Reference",
        mouse_callback,
        {"img_show": img_show}
    )

    while True:
        cv2.imshow("Calibration_Right_Reference", img_show)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            clicked_points = []
            img_show = img.copy()
            cv2.line(img_show, (img_w - 1, 0), (img_w - 1, img_h - 1), (255, 0, 0), 3)
            cv2.putText(
                img_show,
                "RIGHT BORDER REFERENCE (px=0)",
                (max(10, img_w - 420), 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )
            cv2.setMouseCallback(
                "Calibration_Right_Reference",
                mouse_callback,
                {"img_show": img_show}
            )
            print("已清空，重新标定。")

    cv2.destroyAllWindows()

    if len(clicked_points) != len(REAL_DISTANCES):
        print(f"点击点数量不一致：点击了 {len(clicked_points)} 个，但 REAL_DISTANCES 有 {len(REAL_DISTANCES)} 个。")
        return

    # 以最右边竖直线为基准线
    px = [(img_w - 1) - p[0] for p in clicked_points]
    dist = REAL_DISTANCES

    print("\n标定点数据如下：")
    for i, ((x, y), px_i, d) in enumerate(zip(clicked_points, px, dist)):
        print(f"[{i}] x={x}, y={y}, px={px_i}, dist={d}")

    # 自动拟合最优阶数
    best_degree, best_coeffs, all_results = fit_best_polynomial(px, dist, MAX_DEGREE)

    print("\n" + "=" * 70)
    print(f"自动选择的最优阶数：{best_degree}")
    print("拟合系数（从高次到低次）：")
    print(best_coeffs)

    formula = coeffs_to_formula(best_coeffs)
    print("\n最终公式：")
    print("dist = " + formula)

    # 训练误差
    train_pred = np.polyval(best_coeffs, px)
    print(f"\n训练集 RMSE: {rmse(dist, train_pred):.6f}")
    print(f"训练集 MAE : {mae(dist, train_pred):.6f}")

    # 保存结果
    save_data = {
        "image_path": IMAGE_PATH,
        "reference": "right_border",
        "image_width": int(img_w),
        "real_distances": dist,
        "clicked_points_xy": clicked_points,
        "px_from_right": px,
        "best_degree": int(best_degree),
        "best_coeffs": best_coeffs.tolist(),
        "formula": formula,
        "all_fit_results": all_results
    }

    with open(SAVE_JSON, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)

    print(f"\n标定结果已保存到：{SAVE_JSON}")

    # 画拟合曲线
    draw_fit_curve(px, dist, best_coeffs, best_degree)

    # 交互测试
    print("\n现在可以输入 px 值（相对于最右边基准线的像素距离）来计算真实距离。输入 q 退出。")
    while True:
        s = input("请输入 px: ").strip()
        if s.lower() == "q":
            break
        try:
            px_value = float(s)
            d = pixel_to_distance(px_value, best_coeffs)
            print(f"px={px_value:.3f} -> 真实距离={d:.3f} m")
        except Exception as e:
            print(f"输入有误：{e}")


if __name__ == "__main__":
    main()