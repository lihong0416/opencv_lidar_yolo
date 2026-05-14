# 创建一个测试脚本 test_anti_bowling.py

import numpy as np
import matplotlib.pyplot as plt
from demo import AntiBowlingDetector
import os
import pandas as pd
from datetime import datetime
import matplotlib.patches as patches
import matplotlib
import platform
import warnings
warnings.filterwarnings('ignore')

def setup_chinese_font():
    """
    设置中文字体，避免中文乱码
    """
    system = platform.system()
    if system == 'Windows':
        font_name = ['Microsoft YaHei', 'SimHei', 'SimSun', 'FangSong']
    elif system == 'Darwin':
        font_name = ['Arial Unicode MS', 'PingFang SC', 'Hiragino Sans GB']
    else:
        font_name = ['DejaVu Sans', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC']
    
    for font in font_name:
        try:
            matplotlib.rcParams['font.sans-serif'] = [font]
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f"已设置字体: {font}")
            return True
        except:
            continue
    
    print("警告: 未找到中文字体，中文可能显示为乱码")
    return False

# 设置中文字体
setup_chinese_font()

config_dicts = {
    653: {
        40: ((-0.05, 3.25), -90 * np.pi / 180, False),
        41: ((0.05, 3.48), -88.5 * np.pi / 180, True),
        42: ((0.05, 3.48), -89.5 * np.pi / 180, False),
        43: ((0.0, 3.25), -90 * np.pi / 180, False),
        44: ((0.03, 3.45), -89.5 * np.pi / 180, True),
        45: ((0.03, 3.45), -90.9 * np.pi / 180, False),
    },
    654_0: {
        40: ((0.0, 2.95 + 0.3), -91.2 * np.pi / 180, False),
        41: ((0.05, 3.24 + 0.3), -90. * np.pi / 180, True),
        42: ((0.05, 3.24 + 0.3), -91.2 * np.pi / 180, False),
        43: ((0.05, 2.95 + 0.3), -91.5 * np.pi / 180, False),
        44: ((0.02, 3.22 + 0.3), -90 * np.pi / 180, True),
        45: ((0.02, 3.2 + 0.3), -90.6 * np.pi / 180, False),
    },
    654: {
        40: ((0.05, 2.96 + 0.3), -91.7 * np.pi / 180, False),
        41: ((0.05, 3.22 + 0.3), -90 * np.pi / 180, True),
        42: ((0.05, 3.22 + 0.3), -91.5 * np.pi / 180, False),
        43: ((0.0, 2.94 + 0.3), -91.2 * np.pi / 180, False),
        44: ((0.03, 3.22 + 0.3), -90.5 * np.pi / 180, True),
        45: ((0.02, 3.22 + 0.3), -90.6 * np.pi / 180, False),
    },
    652: {
        40: ((-0.05, 2.95 + 0.3), -89.5 * np.pi / 180, False),
        41: ((0.05, 3.18 + 0.3), -87.5 * np.pi / 180, True),
        42: ((0.05, 3.26 + 0.3), -89 * np.pi / 180, False),
        43: ((-0.05, 2.96 + 0.3), -88.5 * np.pi / 180, False),
        44: ((0.0, 3.27 + 0.3), -89 * np.pi / 180, True),
        45: ((-0.05, 3.26 + 0.3), -88 * np.pi / 180, False),
    },
    652_2: {
        40: ((-0.05, 2.95 + 0.3), -92 * np.pi / 180, False),
        41: ((0.05, 3.17 + 0.3), -87. * np.pi / 180, True),
        42: ((0.05, 3.22 + 0.3), -89. * np.pi / 180, False),
        43: ((0.0, 2.95 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.01, 3.21 + 0.3), -89 * np.pi / 180, True),
        45: ((0.01, 3.21 + 0.3), -89 * np.pi / 180, False),
    },
    652_3: {
        40: ((-0.05, 2.94 + 0.3), -90.5 * np.pi / 180, False),
        41: ((0.05, 3.16 + 0.3), -87. * np.pi / 180, True),
        42: ((0.05, 3.21 + 0.3), -89. * np.pi / 180, False),
        43: ((-0.01, 2.94 + 0.3), -89 * np.pi / 180, False),
        44: ((0.03, 3.2 + 0.3), -89 * np.pi / 180, True),
        45: ((0.03, 3.17 + 0.3), -89.5 * np.pi / 180, False),
    },
    655: {
        40: ((0.0, 2.96 + 0.3), -91.5 * np.pi / 180, False),
        41: ((0.03, 3.2 + 0.3), -89.3 * np.pi / 180, True),
        42: ((0.04, 3.22 + 0.3), -89.5 * np.pi / 180, False),
        43: ((0.01, 2.96 + 0.3), -89.8 * np.pi / 180, False),
        44: ((0.03, 3.23 + 0.3), -88.8 * np.pi / 180, True),
        45: ((0.03, 3.23 + 0.3), -88.8 * np.pi / 180, False),
    }
}

def visualize_detection(points, detector, result, height_type, img_save_path, file_name):
    """可视化检测结果 - 只显示ROI和检测范围附近的局部区域"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 获取变换后的点云
    transformed_pts = detector._transform_pts(points, height_type=height_type)
    
    # 获取ROI和所有检测范围的边界
    roi = detector.roi_range
    ranges = [detector.range1, detector.range2, detector.range3, detector.range4]
    
    # 计算所有区域的最小边界框
    all_ranges = [roi] + ranges
    x_min = min([r[0] for r in all_ranges])
    x_max = max([r[2] for r in all_ranges])
    y_min = min([r[1] for r in all_ranges])
    y_max = max([r[3] for r in all_ranges])
    
    # 扩展一点边界以便看得更清楚
    margin_x = 1
    margin_y = 1
    x_min -= margin_x
    x_max += margin_x
    y_min -= margin_y
    y_max += margin_y
    
    # 计算哪些变换后的点在感兴趣区域内
    roi_mask = (transformed_pts[:, 0] >= x_min) & (transformed_pts[:, 0] <= x_max) & \
               (transformed_pts[:, 1] >= y_min) & (transformed_pts[:, 1] <= y_max)
    
    # 原始点云显示
    axes[0].scatter(points[:, 0], points[:, 1], s=1, alpha=0.3, c='blue')
    axes[0].set_title(f"原始点云 - {file_name}")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_aspect('equal', 'box')
    
    # 变换后的点云 - 只显示感兴趣区域内的点
    if roi_mask.any():
        axes[1].scatter(transformed_pts[roi_mask, 0], transformed_pts[roi_mask, 1], 
                       s=3, alpha=0.7, c='red', label='变换后点云')
    
    # 绘制各个检测范围
    ranges = [detector.range1, detector.range2, detector.range3, detector.range4]
    colors = ['red', 'green', 'orange', 'purple']
    labels = ['range1', 'range2', 'range3', 'range4']
    
    for r, color, label in zip(ranges, colors, labels):
        axes[1].add_patch(plt.Rectangle(
            (r[0], r[1]), r[2]-r[0], r[3]-r[1],
            fill=False, edgecolor=color, linewidth=1.5, linestyle='--', label=label
        ))
    
    axes[1].set_title(f"变换后点云 (检测结果: 侧面减速={result.side_limit_signal})")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")
    axes[1].set_xlim(x_min, x_max)
    axes[1].set_ylim(y_min, y_max)
    axes[1].grid(True, alpha=0.3)
    
    # 只显示在区域内的检测范围
    handles, labels = axes[1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[1].legend(by_label.values(), by_label.keys(), loc='upper right')
    axes[1].set_aspect('equal', 'box')
    
    # 在图形右侧添加检测结果
    info_text = (f"检测结果:\n\n"
                 f"文件: {file_name}\n\n"
                 f"设备ID: {result.device_id}\n\n"
                 f"侧面减速信号: {result.side_limit_signal}\n\n"
                 f"侧面停止信号: {result.side_stop_signal}\n\n"
                 f"向下减速信号: {result.lower_limit_signal}\n\n"
                 f"向下停止信号: {result.lower_stop_signal}")
    
    # 在图形右侧添加文本框
    fig.text(0.85, 0.5, info_text, ha='left', fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9, 
                      edgecolor='blue', linewidth=2))
    
    plt.savefig(img_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # 关闭图形，释放内存

def process_single_file(npy_path, output_dir, gantry_id, device_id, height_type, hoist_height, trolley_pos):
    """
    处理单个npy文件
    
    参数:
    npy_path: npy文件路径
    output_dir: 输出目录
    gantry_id: 大车ID
    device_id: 设备ID
    height_type: 高度类型
    hoist_height: 起升高度
    trolley_pos: 小车位置
    """
    try:
        # 加载数据
        data = np.load(npy_path)
        
        # 取出二维点
        points_2d = data[:, :2]
        
        # 获取文件名（不带扩展名）
        file_name = os.path.splitext(os.path.basename(npy_path))[0]
        
        # 创建检测器实例
        config_dict = config_dicts[gantry_id]
        translation, angle_rad, need_Mirror = config_dict[device_id]
        
        detector = AntiBowlingDetector(
            angle_rad=angle_rad,
            translation9=translation,
            roi_range=None,
            need_mirror=need_Mirror
        )
        
        # 调用检测方法
        result = detector.detect(
            device_id=device_id,
            points=points_2d,
            height_type=height_type,
            hoist_height=hoist_height,
            trolley_pos=trolley_pos
        )
        
        # 创建输出图片路径
        img_save_path = os.path.join(output_dir, f"{file_name}.png")
        
        # 可视化结果
        visualize_detection(points_2d, detector, result, height_type, img_save_path, file_name)
        
        # 返回结果
        return {
            'file_name': file_name,
            'device_id': result.device_id,
            'side_limit_signal': result.side_limit_signal,
            'side_stop_signal': result.side_stop_signal,
            'lower_limit_signal': result.lower_limit_signal,
            'lower_stop_signal': result.lower_stop_signal,
            'status': 'success',
            'error_message': ''
        }
        
    except Exception as e:
        print(f"处理文件 {npy_path} 时出错: {e}")
        return {
            'file_name': os.path.basename(npy_path),
            'device_id': device_id,
            'side_limit_signal': None,
            'side_stop_signal': None,
            'lower_limit_signal': None,
            'lower_stop_signal': None,
            'status': 'error',
            'error_message': str(e)
        }

def batch_process(input_dir, output_dir, gantry_id, device_id, height_type=2, hoist_height=6.09, trolley_pos=10.0):
    """
    批量处理文件夹中的所有npy文件
    
    参数:
    input_dir: 输入文件夹路径，包含npy文件
    output_dir: 输出文件夹路径，用于保存结果图片和CSV
    gantry_id: 大车ID
    device_id: 设备ID
    height_type: 高度类型，默认为2
    hoist_height: 起升高度，默认为6.09
    trolley_pos: 小车位置，默认为10.0
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 查找所有npy文件
    npy_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.npy'):
                npy_files.append(os.path.join(root, file))
    
    print(f"找到 {len(npy_files)} 个npy文件")
    
    if len(npy_files) == 0:
        print("没有找到任何npy文件")
        return
    
    # 处理所有文件
    results = []
    for i, npy_path in enumerate(npy_files, 1):
        print(f"正在处理文件 {i}/{len(npy_files)}: {os.path.basename(npy_path)}")
        
        result = process_single_file(
            npy_path=npy_path,
            output_dir=output_dir,
            gantry_id=gantry_id,
            device_id=device_id,
            height_type=height_type,
            hoist_height=hoist_height,
            trolley_pos=trolley_pos
        )
        
        results.append(result)
        
        # 打印处理结果
        if result['status'] == 'success':
            print(f"  设备ID: {result['device_id']}, 侧面减速: {result['side_limit_signal']}, "
                  f"侧面停止: {result['side_stop_signal']}")
        else:
            print(f"  处理失败: {result['error_message']}")
    
    # 保存结果到CSV文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"detection_results_{timestamp}.csv")
    
    # 转换为DataFrame
    df = pd.DataFrame(results)
    
    # 重新排列列顺序
    column_order = ['file_name', 'device_id', 'side_limit_signal', 'side_stop_signal', 
                    'lower_limit_signal', 'lower_stop_signal', 'status', 'error_message']
    df = df[column_order]
    
    # 保存到CSV
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n处理完成！结果已保存到: {csv_path}")
    
    # 打印统计信息
    success_count = sum(1 for r in results if r['status'] == 'success')
    error_count = sum(1 for r in results if r['status'] == 'error')
    
    print(f"\n统计信息:")
    print(f"  成功处理: {success_count} 个文件")
    print(f"  处理失败: {error_count} 个文件")
    
    if success_count > 0:
        # 统计信号情况
        side_limit_count = sum(1 for r in results if r.get('side_limit_signal') == 1)
        side_stop_count = sum(1 for r in results if r.get('side_stop_signal') == 1)
        lower_limit_count = sum(1 for r in results if r.get('lower_limit_signal') == 1)
        lower_stop_count = sum(1 for r in results if r.get('lower_stop_signal') == 1)
        
        print(f"\n信号统计:")
        print(f"  侧面减速信号: {side_limit_count} 个文件")
        print(f"  侧面停止信号: {side_stop_count} 个文件")
        print(f"  向下减速信号: {lower_limit_count} 个文件")
        print(f"  向下停止信号: {lower_stop_count} 个文件")

if __name__ == "__main__":
    # 设置参数
    gantry_id = 653  # 大车ID
    device_id = 43   # 传感器ID
    height_type = 1  # 高度类型
    hoist_height=6.09
    trolley_pos=10.0
    
    # 输入文件夹路径（包含npy文件）
    # 注意：这里可以是一个包含子文件夹的目录，代码会递归查找所有npy文件
    input_dir = r"E:\work\port\data\diexiang\3-10\laser_43_20260310_1535"
    
    # 输出文件夹路径
    output_dir = r"E:\work\port\data\diexiang\3-10\laser_43_20260310_1535_results_6"
    
    # 运行批量处理
    batch_process(
        input_dir=input_dir,
        output_dir=output_dir,
        gantry_id=gantry_id,
        device_id=device_id,
        height_type=height_type,
        hoist_height=hoist_height,
        trolley_pos=trolley_pos
    )