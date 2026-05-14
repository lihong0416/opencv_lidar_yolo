import cv2
import json
import numpy as np
import matplotlib.pyplot as plt


# =========================
# 1. 配置区：改这里
# =========================

IMAGE_PATH = r"D:\zhenjue_pro\find_distance\ceju\653_C19.jpg"   # 改成你的图片路径

# 真实距离（单位：米）
# 顺序要和你点击的点顺序完全一致
'''
REAL_DISTANCES = [
    1.5, 2.7, 6, 9, 13, 16
]
'''
REAL_DISTANCES = [
    16, 13, 9, 6, 2.7, 1.5, 0
]
# 最大拟合阶数（会自动从 1 到 MAX_DEGREE 尝试）
MAX_DEGREE = 5

# 绘图时最多画到几阶
PLOT_MAX_DEGREE = 4

# 标定结果保存路径
SAVE_JSON = "calibration_result_653_C19.json"


# =========================
# 2. 全局变量
# =========================
clicked_points = []   # [(x, y), ...]


# =========================
# 3. 鼠标回调：点击标定点
# =========================
def mouse_callback(event, x, y, flags, param):
    global clicked_points
    img_show = param["img_show"]

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < len(REAL_DISTANCES):
            clicked_points.append((x, y))
            idx = len(clicked_points) - 1
            dist = REAL_DISTANCES[idx]

            # 画点
            cv2.circle(img_show, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(
                img_show,
                f"{idx}: {dist}m, x={x}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            print(f"[{idx}] 点击点: (x={x}, y={y}) -> px={x}, dist={dist} m")
        else:
            print("标定点数量已经够了，不需要再点。")


# =========================
# 4. 多项式工具函数
# =========================
def poly_predict(coeffs, x):
    return np.polyval(coeffs, x)


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def loocv_rmse(px, dist, degree):
    """
    留一交叉验证 RMSE
    用来选择更稳的多项式阶数，避免只看训练误差过拟合
    """
    n = len(px)
    preds = []
    gts = []

    for i in range(n):
        train_x = np.delete(px, i)
        train_y = np.delete(dist, i)

        # 点数必须大于阶数
        if len(train_x) <= degree:
            return np.inf

        coeffs = np.polyfit(train_x, train_y, degree)
        pred = np.polyval(coeffs, px[i])

        preds.append(pred)
        gts.append(dist[i])

    preds = np.array(preds)
    gts = np.array(gts)
    return rmse(gts, preds)


def fit_best_polynomial(px, dist, max_degree=5):
    """
    自动尝试 1~max_degree 阶，按 LOOCV RMSE 选最优阶数
    """
    px = np.array(px, dtype=np.float64)
    dist = np.array(dist, dtype=np.float64)

    best_degree = None
    best_cv_rmse = np.inf
    results = []

    max_degree = min(max_degree, len(px) - 1)

    for degree in range(1, max_degree + 1):
        cv_err = loocv_rmse(px, dist, degree)

        coeffs = np.polyfit(px, dist, degree)
        pred_train = np.polyval(coeffs, px)

        train_rmse = rmse(dist, pred_train)
        train_mae = mae(dist, pred_train)

        result = {
            "degree": degree,
            "cv_rmse": float(cv_err),
            "train_rmse": float(train_rmse),
            "train_mae": float(train_mae),
            "coeffs": coeffs.tolist()
        }
        results.append(result)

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

    return best_degree, best_coeffs, results


def coeffs_to_formula(coeffs):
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


def pixel_to_distance(px_value, coeffs):
    return float(np.polyval(coeffs, px_value))


# =========================
# 5. 可视化拟合结果：一阶到四阶都画出来
# =========================
def draw_fit_curves_all(px, dist, all_results, best_degree, plot_max_degree=4):
    px = np.array(px, dtype=np.float64)
    dist = np.array(dist, dtype=np.float64)

    x_min, x_max = px.min(), px.max()
    xs = np.linspace(x_min, x_max, 500)

    plt.figure(figsize=(12, 7))

    # 先画标定点
    plt.scatter(px, dist, s=70, color="black", label="Calibration Points", zorder=5)

    # 依次画 1~plot_max_degree 阶
    for result in all_results:
        degree = result["degree"]
        if degree > plot_max_degree:
            continue

        coeffs = np.array(result["coeffs"], dtype=np.float64)
        ys = np.polyval(coeffs, xs)

        label = (
            f"degree={degree} | "
            f"LOOCV={result['cv_rmse']:.3f} | "
            f"TrainRMSE={result['train_rmse']:.3f}"
        )

        # 最优阶数加粗显示
        if degree == best_degree:
            plt.plot(xs, ys, linewidth=3.0, label=label + "  [BEST]")
        else:
            plt.plot(xs, ys, linewidth=1.8, linestyle="--", label=label)

    plt.xlabel("Pixel x (distance from left border)")
    plt.ylabel("Real Distance (m)")
    plt.title("Pixel-to-Distance Calibration (Degree 1 to 4)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# =========================
# 6. 主流程
# =========================
def main():
    global clicked_points

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"图片读取失败：{IMAGE_PATH}")

    img_show = img.copy()

    # 画最左边参考竖线 x=0
    cv2.line(img_show, (0, 0), (0, img_show.shape[0] - 1), (255, 0, 0), 3)
    cv2.putText(
        img_show,
        "x=0 (left border reference)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    print("=" * 60)
    print("请按 REAL_DISTANCES 的顺序，依次点击标定点。")
    print("建议统一点击：雪糕筒底部中心 / 与地面接触位置中心。")
    print("按键说明：")
    print("  q  -> 完成点击并开始拟合")
    print("  r  -> 清空重来")
    print("=" * 60)

    cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Calibration", mouse_callback, {"img_show": img_show})

    while True:
        cv2.imshow("Calibration", img_show)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            clicked_points = []
            img_show = img.copy()
            cv2.line(img_show, (0, 0), (0, img_show.shape[0] - 1), (255, 0, 0), 3)
            cv2.putText(
                img_show,
                "x=0 (left border reference)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )
            cv2.setMouseCallback("Calibration", mouse_callback, {"img_show": img_show})
            print("已清空，重新标定。")

    cv2.destroyAllWindows()

    if len(clicked_points) != len(REAL_DISTANCES):
        print(f"你点击了 {len(clicked_points)} 个点，但 REAL_DISTANCES 有 {len(REAL_DISTANCES)} 个值。")
        print("数量不一致，无法拟合。")
        return

    # 以左边界 x=0 为参考，所以 px 就是点击点的 x 坐标
    px = [p[0] for p in clicked_points]
    dist = REAL_DISTANCES

    print("\n标定数据：")
    for i, (p, d) in enumerate(zip(clicked_points, dist)):
        print(f"[{i}] px={p[0]}, y={p[1]}, dist={d}")

    # 自动选最优阶数
    best_degree, best_coeffs, all_results = fit_best_polynomial(px, dist, MAX_DEGREE)

    print("\n" + "=" * 60)
    print(f"自动选择的最优阶数：{best_degree}")
    print("拟合系数（从高次到低次）：")
    print(best_coeffs)

    formula = coeffs_to_formula(best_coeffs)
    print("\n最终公式：")
    print("dist = " + formula)

    # 训练集误差
    pred_train = np.polyval(best_coeffs, px)
    print(f"\n训练集 RMSE: {rmse(np.array(dist), pred_train):.6f}")
    print(f"训练集 MAE : {mae(np.array(dist), pred_train):.6f}")

    # 保存结果
    save_data = {
        "image_path": IMAGE_PATH,
        "real_distances": dist,
        "clicked_points": clicked_points,
        "px": px,
        "best_degree": best_degree,
        "best_coeffs": best_coeffs.tolist(),
        "formula": formula,
        "fit_results": all_results
    }

    with open(SAVE_JSON, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)

    print(f"\n标定结果已保存到: {SAVE_JSON}")

    # 画 1~4 阶拟合曲线
    draw_fit_curves_all(px, dist, all_results, best_degree, plot_max_degree=PLOT_MAX_DEGREE)

    # 测试输入
    print("\n现在可以输入像素 x，计算真实距离。输入 q 退出。")
    while True:
        s = input("请输入像素 x: ").strip()
        if s.lower() == "q":
            break
        try:
            px_value = float(s)
            d = pixel_to_distance(px_value, best_coeffs)
            print(f"像素 x={px_value:.3f} -> 真实距离={d:.3f} m")
        except Exception as e:
            print(f"输入有误：{e}")


if __name__ == "__main__":
    main()