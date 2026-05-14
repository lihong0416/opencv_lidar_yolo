#!/usr/bin/env python3
"""
PAVO2数据保存工具类
提供简单的接口来控制和保存PAVO2数据
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Empty
import time


class PAVO2SaveController(Node):
    """PAVO2数据保存控制器"""
    
    def __init__(self):
        super().__init__('pavo2_save_controller')
        
        # 创建服务客户端
        self.save_single_client = self.create_client(Empty, 'save_single_frame')
        self.start_recording_client = self.create_client(Empty, 'start_recording')
        self.stop_recording_client = self.create_client(Empty, 'stop_recording')
        
        # 等待服务可用
        self.get_logger().info('等待PAVO2数据保存服务...')
        self.save_single_client.wait_for_service(timeout_sec=10.0)
        self.start_recording_client.wait_for_service(timeout_sec=10.0)
        self.stop_recording_client.wait_for_service(timeout_sec=10.0)
        
        self.get_logger().info('PAVO2数据保存服务已连接')
    
    def save_single_frame(self):
        """保存单帧数据"""
        try:
            request = Empty.Request()
            future = self.save_single_client.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            
            if future.result() is not None:
                self.get_logger().info('单帧数据保存成功')
                return True
            else:
                self.get_logger().error('单帧数据保存失败')
                return False
        except Exception as e:
            self.get_logger().error(f'保存单帧数据时出错: {str(e)}')
            return False
    
    def start_recording(self):
        """开始录制"""
        try:
            request = Empty.Request()
            future = self.start_recording_client.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            
            if future.result() is not None:
                self.get_logger().info('开始录制PAVO2数据')
                return True
            else:
                self.get_logger().error('开始录制失败')
                return False
        except Exception as e:
            self.get_logger().error(f'开始录制时出错: {str(e)}')
            return False
    
    def stop_recording(self):
        """停止录制"""
        try:
            request = Empty.Request()
            future = self.stop_recording_client.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            
            if future.result() is not None:
                self.get_logger().info('停止录制PAVO2数据')
                return True
            else:
                self.get_logger().error('停止录制失败')
                return False
        except Exception as e:
            self.get_logger().error(f'停止录制时出错: {str(e)}')
            return False
    
    def record_for_duration(self, duration_seconds: int):
        """录制指定时长"""
        if self.start_recording():
            self.get_logger().info(f'开始录制{duration_seconds}秒...')
            time.sleep(duration_seconds)
            return self.stop_recording()
        return False


def main():
    """简单的命令行工具"""
    rclpy.init()
    
    controller = PAVO2SaveController()
    
    print("PAVO2数据保存控制工具")
    print("1. 保存单帧数据")
    print("2. 开始录制")
    print("3. 停止录制")
    print("4. 录制指定时长")
    
    try:
        while rclpy.ok():
            choice = input("\n请选择操作 (1-4, q退出): ").strip()
            
            if choice == 'q':
                break
            elif choice == '1':
                controller.save_single_frame()
            elif choice == '2':
                controller.start_recording()
            elif choice == '3':
                controller.stop_recording()
            elif choice == '4':
                try:
                    duration = int(input("输入录制时长(秒): "))
                    controller.record_for_duration(duration)
                except ValueError:
                    print("请输入有效的数字")
            else:
                print("无效选择")
                
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    finally:
        controller.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
