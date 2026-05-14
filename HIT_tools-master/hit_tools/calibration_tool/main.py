#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雷达标定工具 v2.0
主入口文件

使用方法:
    1. GUI模式（默认）:
        python main.py
        
    2. 命令行模式:
        python main.py --cli --lvx <path> --output <dir>
"""

import sys
import os
import argparse

# 确保可以导入本包及 config_tools/common
_this_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _this_dir)
_config_tools_dir = os.path.dirname(_this_dir)
if _config_tools_dir not in sys.path:
    sys.path.insert(0, _config_tools_dir)


def run_gui():
    """运行GUI模式"""
    from PyQt5.QtWidgets import QApplication
    from gui.main_window import MainWindow
    
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    # 使用默认样式，不再使用自定义样式表
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


def run_cli(args):
    """运行命令行模式"""
    import numpy as np
    from core.lvx_converter import LvxConverter
    from core.calibrator import GroundCalibrator, CalibrationParams
    from core.detector import ObstacleDetector, DetectionParams
    
    print("=" * 60)
    print("雷达标定工具 v2.0 - 命令行模式")
    print("=" * 60)
    
    converter = LvxConverter()
    calibrator = GroundCalibrator()
    detector = ObstacleDetector()
    
    # 1. 转换LVX文件
    if args.lvx:
        print(f"\n[1] 转换LVX文件: {args.lvx}")
        frames = converter.convert_file(args.lvx, args.frame_num)
        if not frames:
            print("错误: 转换失败")
            return
        
        print(f"    转换完成, 帧数: {len(frames)}")
        print(f"    雷达SN: {converter.lidar_sn}")
        
        frame = frames[0]
        calibrator.load_points(frame.points, frame.reflectivity)
        
        # 保存PCD
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            pcd_path = os.path.join(args.output, "converted.pcd")
            converter.save_frame_as_pcd(frame, pcd_path)
            print(f"    PCD已保存: {pcd_path}")
    
    # 或加载PCD文件
    elif args.pcd:
        print(f"\n[1] 加载PCD文件: {args.pcd}")
        calibrator.load_pcd(args.pcd)
        print(f"    点数: {len(calibrator.raw_points)}")
    
    else:
        print("错误: 请指定 --lvx 或 --pcd 参数")
        return
    
    # 2. 执行标定
    print(f"\n[2] 执行标定")
    params = CalibrationParams()
    params.distance_threshold = args.distance_threshold
    params.x_offset = args.x_offset
    params.y_offset = args.y_offset
    params.z_offset = args.z_offset
    params.radar_yaw_deg = args.yaw_deg
    params.auto_yaw = args.auto_yaw
    
    result = calibrator.calibrate(params)
    
    print(f"    地面平面: {result.ground_plane}")
    print(f"    偏航角: {result.yaw_angle_deg:.2f}°")
    print(f"    校准质量: {result.quality}")
    
    # 3. 执行检测
    if args.detect:
        print(f"\n[3] 执行障碍物检测")
        det_params = DetectionParams()
        det_params.roi_y1 = args.y1
        det_params.roi_y2 = args.y2
        
        det_result = detector.detect(
            calibrator.raw_pcd,
            result.T_final,
            det_params
        )
        
        print(f"    ROI点数: {det_result.roi_point_count}")
        print(f"    障碍物点数: {det_result.filtered_point_count}")
        print(f"    最近障碍物: {det_result.x_min:.3f}m")
    
    # 4. 输出配置
    print(f"\n[4] 生成配置")
    print("-" * 60)
    T = result.T_final
    device_id = args.device_id
    
    print(f"        {device_id}: (")
    print("            np.array(")
    print("                [")
    print(f"                    [{T[0,0]:.8f}, {T[0,1]:.8f}, {T[0,2]:.8f}, {T[0,3]:.8f}],")
    print(f"                    [{T[1,0]:.8f}, {T[1,1]:.8f}, {T[1,2]:.8f}, {T[1,3]:.8f}],")
    print(f"                    [{T[2,0]:.8f}, {T[2,1]:.8f}, {T[2,2]:.8f}, {T[2,3]:.8f}],")
    print(f"                    [{T[3,0]:.8f}, {T[3,1]:.8f}, {T[3,2]:.8f}, {T[3,3]:.8f}],")
    print("                ]")
    print("            ),")
    print(f"            {args.y1},")
    print(f"            {args.y2},")
    print("        ),")
    print("-" * 60)
    
    # 5. 保存结果
    if args.output:
        os.makedirs(args.output, exist_ok=True)
        
        # 保存变换矩阵
        matrix_path = os.path.join(args.output, "T_final.txt")
        np.savetxt(matrix_path, result.T_final, fmt='%.8f', delimiter=',')
        print(f"\n变换矩阵已保存: {matrix_path}")
        
        # 保存校准后的点云
        pcd_calibrated = calibrator.get_transformed_pcd()
        calibrated_path = os.path.join(args.output, "calibrated.pcd")
        import open3d as o3d
        o3d.io.write_point_cloud(calibrated_path, pcd_calibrated)
        print(f"校准点云已保存: {calibrated_path}")
    
    # 6. 可视化
    if args.visualize:
        print("\n[5] 可视化...")
        calibrator.visualize()
        
        if args.detect:
            detector.visualize()
    
    print("\n完成!")


def main():
    parser = argparse.ArgumentParser(
        description="雷达标定工具 v2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # 模式选择
    parser.add_argument("--cli", action="store_true", help="使用命令行模式（默认GUI）")
    
    # 输入文件
    parser.add_argument("--lvx", type=str, help="LVX/LVX2文件路径")
    parser.add_argument("--pcd", type=str, help="PCD文件路径")
    parser.add_argument("--frame-num", type=int, default=20, help="LVX合并帧数")
    
    # 输出
    parser.add_argument("--output", "-o", type=str, help="输出目录")
    parser.add_argument("--device-id", type=int, default=10, help="设备ID")
    
    # 标定参数
    parser.add_argument("--distance-threshold", type=float, default=0.1, help="RANSAC距离阈值")
    parser.add_argument("--x-offset", type=float, default=-0.4, help="X偏移")
    parser.add_argument("--y-offset", type=float, default=0.0, help="Y偏移")
    parser.add_argument("--z-offset", type=float, default=0.0, help="Z偏移")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="偏航角(度)")
    parser.add_argument("--auto-yaw", action="store_true", help="自动检测偏航角")
    
    # 检测参数
    parser.add_argument("--detect", action="store_true", help="执行障碍物检测")
    parser.add_argument("--y1", type=float, default=-1.0, help="ROI Y下限")
    parser.add_argument("--y2", type=float, default=1.0, help="ROI Y上限")
    
    # 可视化
    parser.add_argument("--visualize", "-v", action="store_true", help="显示可视化")
    
    args = parser.parse_args()
    
    if args.cli:
        run_cli(args)
    else:
        run_gui()


if __name__ == "__main__":
    main()
