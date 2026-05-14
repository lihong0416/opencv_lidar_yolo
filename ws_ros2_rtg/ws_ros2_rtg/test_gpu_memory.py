#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU显存占用测试脚本
比较原版节点和去除异常上报模块的test节点的显存占用差异
"""

import subprocess
import time
import signal
import os
import sys
from datetime import datetime

class GPUMemoryTester:
    def __init__(self):
        self.original_node_process = None
        self.test_node_process = None
        self.results = {
            'original': {
                'start_memory': 0,
                'end_memory': 0,
                'peak_memory': 0,
                'avg_memory': 0,
                'memory_samples': []
            },
            'test': {
                'start_memory': 0,
                'end_memory': 0,
                'peak_memory': 0,
                'avg_memory': 0,
                'memory_samples': []
            }
        }
        
    def get_gpu_memory_usage(self):
        """获取GPU显存使用情况"""
        try:
            # 使用nvidia-smi获取显存使用情况
            result = subprocess.run([
                'nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'
            ], capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0:
                # 返回所有GPU的显存使用量（MB）
                memory_usage = [int(x.strip()) for x in result.stdout.strip().split('\n')]
                # 返回所有GPU显存的总和
                total_memory = sum(memory_usage)
                return total_memory, memory_usage
            else:
                print(f"nvidia-smi命令执行失败: {result.stderr}")
                return None, None
        except Exception as e:
            print(f"获取GPU显存使用情况失败: {e}")
            return None, None
    
    def get_total_gpu_memory(self):
        """获取GPU总显存"""
        try:
            result = subprocess.run([
                'nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'
            ], capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0:
                total_memory = [int(x.strip()) for x in result.stdout.strip().split('\n')]
                # 返回所有GPU显存的总和
                total_sum = sum(total_memory)
                return total_sum, total_memory
            else:
                return None, None
        except Exception as e:
            print(f"获取GPU总显存失败: {e}")
            return None, None
    
    def monitor_memory_usage(self, duration_seconds, node_type):
        """监控指定时间内的显存使用情况"""
        print(f"\n开始监控{node_type}节点的显存使用情况，持续{duration_seconds}秒...")
        
        start_time = time.time()
        memory_samples = []
        peak_memory = 0
        
        while time.time() - start_time < duration_seconds:
            total_memory, individual_memory = self.get_gpu_memory_usage()
            if total_memory is not None:
                memory_samples.append(total_memory)
                peak_memory = max(peak_memory, total_memory)
                
                # 每10秒输出一次当前显存使用情况
                elapsed = time.time() - start_time
                if int(elapsed) % 10 == 0 and elapsed > 0:
                    gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(individual_memory)])
                    print(f"  {node_type}节点 - 运行时间: {elapsed:.0f}s, 总显存: {total_memory}MB ({gpu_info})")
            
            time.sleep(1)  # 每秒采样一次
        
        # 计算统计数据
        if memory_samples:
            start_memory = memory_samples[0]
            end_memory = memory_samples[-1]
            avg_memory = sum(memory_samples) / len(memory_samples)
            
            self.results[node_type] = {
                'start_memory': start_memory,
                'end_memory': end_memory,
                'peak_memory': peak_memory,
                'avg_memory': avg_memory,
                'memory_samples': memory_samples
            }
            
            print(f"{node_type}节点显存监控完成:")
            print(f"  启动时显存: {start_memory}MB")
            print(f"  结束时显存: {end_memory}MB")
            print(f"  峰值显存: {peak_memory}MB")
            print(f"  平均显存: {avg_memory:.1f}MB")
        else:
            print(f"警告: 未能获取{node_type}节点的显存数据")
    
    def start_node(self, node_command, node_name):
        """启动节点"""
        print(f"\n启动{node_name}节点: {node_command}")
        try:
            process = subprocess.Popen(
                node_command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid  # 创建新的进程组
            )
            print(f"{node_name}节点已启动，PID: {process.pid}")
            return process
        except Exception as e:
            print(f"启动{node_name}节点失败: {e}")
            return None
    
    def stop_node(self, process, node_name):
        """停止节点"""
        if process is None:
            return
        
        print(f"\n停止{node_name}节点...")
        try:
            # 发送SIGTERM信号到进程组
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            
            # 等待进程结束
            try:
                process.wait(timeout=10)
                print(f"{node_name}节点已正常停止")
            except subprocess.TimeoutExpired:
                # 如果10秒内没有结束，强制杀死
                print(f"{node_name}节点未在10秒内停止，强制杀死...")
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                process.wait()
                print(f"{node_name}节点已强制停止")
        except Exception as e:
            print(f"停止{node_name}节点时出错: {e}")
    
    def run_test(self):
        """运行完整的显存测试"""
        print("=" * 80)
        print("GPU显存占用测试开始")
        print("=" * 80)
        
        # 获取GPU信息
        total_memory_sum, total_memory_list = self.get_total_gpu_memory()
        if total_memory_sum is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(total_memory_list)])
            print(f"GPU总显存: {total_memory_sum}MB ({gpu_info})")
        
        # 获取初始显存使用情况
        initial_memory_sum, initial_memory_list = self.get_gpu_memory_usage()
        if initial_memory_sum is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(initial_memory_list)])
            print(f"初始显存使用: {initial_memory_sum}MB ({gpu_info})")
        
        try:
            # 第一阶段：测试原版节点
            print("\n" + "=" * 50)
            print("第一阶段：测试原版节点")
            print("=" * 50)
            
            # 启动原版节点
            original_command = "ros2 run algl_person_detect_package algl_person_detect_gantry_node"
            self.original_node_process = self.start_node(original_command, "原版")
            
            if self.original_node_process is None:
                print("原版节点启动失败，测试终止")
                return
            
            # 等待节点完全启动
            print("等待原版节点完全启动...")
            time.sleep(60)
            
            # 监控原版节点显存使用情况
            self.monitor_memory_usage(60, "原版")
            
            # 停止原版节点
            self.stop_node(self.original_node_process, "原版")
            self.original_node_process = None
            
            # 等待系统稳定
            print("\n等待系统稳定...")
            time.sleep(30)
            
            # 第二阶段：测试test节点
            print("\n" + "=" * 50)
            print("第二阶段：测试test节点")
            print("=" * 50)
            
            # 启动test节点
            test_command = "ros2 run algl_person_detect_package test"
            self.test_node_process = self.start_node(test_command, "test")
            
            if self.test_node_process is None:
                print("test节点启动失败，测试终止")
                return
            
            # 等待节点完全启动
            print("等待test节点完全启动...")
            time.sleep(60)
            
            # 监控test节点显存使用情况
            self.monitor_memory_usage(60, "test")
            
            # 停止test节点
            self.stop_node(self.test_node_process, "test")
            self.test_node_process = None
            
            # 输出测试结果
            self.print_results()
            
        except KeyboardInterrupt:
            print("\n测试被用户中断")
        except Exception as e:
            print(f"\n测试过程中出现错误: {e}")
        finally:
            # 确保所有进程都被停止
            if self.original_node_process:
                self.stop_node(self.original_node_process, "原版")
            if self.test_node_process:
                self.stop_node(self.test_node_process, "test")
    
    def print_results(self):
        """输出测试结果"""
        print("\n" + "=" * 80)
        print("测试结果汇总")
        print("=" * 80)
        
        original = self.results['original']
        test = self.results['test']
        
        if original.get('memory_samples') and test.get('memory_samples') and len(original['memory_samples']) > 0 and len(test['memory_samples']) > 0:
            print(f"{'指标':<20} {'原版节点':<15} {'test节点':<15} {'差值':<15}")
            print("-" * 65)
            
            # 启动时显存
            start_diff = test['start_memory'] - original['start_memory']
            print(f"{'启动时显存(MB)':<20} {original['start_memory']:<15} {test['start_memory']:<15} {start_diff:+<15}")
            
            # 结束时显存
            end_diff = test['end_memory'] - original['end_memory']
            print(f"{'结束时显存(MB)':<20} {original['end_memory']:<15} {test['end_memory']:<15} {end_diff:+<15}")
            
            # 峰值显存
            peak_diff = test['peak_memory'] - original['peak_memory']
            print(f"{'峰值显存(MB)':<20} {original['peak_memory']:<15} {test['peak_memory']:<15} {peak_diff:+<15}")
            
            # 平均显存
            avg_diff = test['avg_memory'] - original['avg_memory']
            print(f"{'平均显存(MB)':<20} {original['avg_memory']:<15.1f} {test['avg_memory']:<15.1f} {avg_diff:+<15.1f}")
            
            print("\n" + "=" * 80)
            print("结论分析")
            print("=" * 80)
            
            if avg_diff < 0:
                print(f"✅ test节点平均显存占用比原版节点少 {abs(avg_diff):.1f}MB")
                print("   异常上报模块确实消耗了显存资源")
            elif avg_diff > 0:
                print(f"⚠️  test节点平均显存占用比原版节点多 {avg_diff:.1f}MB")
                print("   可能测试环境存在差异，建议重新测试")
            else:
                print("📊 两个节点的显存占用基本相同")
                print("   异常上报模块对显存的影响很小")
            
            # 保存详细结果到文件
            self.save_results_to_file()
            
        else:
            print("❌ 测试数据不完整，无法生成结果")
    
    def save_results_to_file(self):
        """保存测试结果到文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gpu_memory_test_results_{timestamp}.txt"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("GPU显存占用测试结果\n")
                f.write("=" * 50 + "\n")
                f.write(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                original = self.results['original']
                test = self.results['test']
                
                f.write("原版节点显存数据:\n")
                f.write(f"  启动时: {original['start_memory']}MB\n")
                f.write(f"  结束时: {original['end_memory']}MB\n")
                f.write(f"  峰值: {original['peak_memory']}MB\n")
                f.write(f"  平均: {original['avg_memory']:.1f}MB\n\n")
                
                f.write("test节点显存数据:\n")
                f.write(f"  启动时: {test['start_memory']}MB\n")
                f.write(f"  结束时: {test['end_memory']}MB\n")
                f.write(f"  峰值: {test['peak_memory']}MB\n")
                f.write(f"  平均: {test['avg_memory']:.1f}MB\n\n")
                
                f.write("差值分析:\n")
                f.write(f"  平均显存差值: {test['avg_memory'] - original['avg_memory']:+.1f}MB\n")
                f.write(f"  峰值显存差值: {test['peak_memory'] - original['peak_memory']:+}MB\n")
                
            print(f"详细测试结果已保存到: {filename}")
        except Exception as e:
            print(f"保存测试结果失败: {e}")

def test_gpu_detection():
    """测试GPU检测功能"""
    print("测试GPU检测功能...")
    tester = GPUMemoryTester()
    
    # 测试获取GPU总显存
    total_memory_sum, total_memory_list = tester.get_total_gpu_memory()
    if total_memory_sum is not None:
        gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(total_memory_list)])
        print(f"✅ GPU总显存检测成功: {total_memory_sum}MB ({gpu_info})")
    else:
        print("❌ GPU总显存检测失败")
        return False
    
    # 测试获取当前显存使用
    current_memory_sum, current_memory_list = tester.get_gpu_memory_usage()
    if current_memory_sum is not None:
        gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(current_memory_list)])
        print(f"✅ 当前显存使用检测成功: {current_memory_sum}MB ({gpu_info})")
    else:
        print("❌ 当前显存使用检测失败")
        return False
    
    print("✅ GPU检测功能正常")
    return True

def main():
    """主函数"""
    print("GPU显存占用测试脚本")
    print("此脚本将比较原版节点和去除异常上报模块的test节点的显存占用差异")
    
    # 首先测试GPU检测功能
    if not test_gpu_detection():
        print("❌ GPU检测失败，请检查nvidia-smi是否可用")
        return
    
    print("\n测试流程:")
    print("1. 启动原版节点，等待60秒完全启动")
    print("2. 监控原版节点显存使用60秒")
    print("3. 停止原版节点，等待30秒系统稳定")
    print("4. 启动test节点，等待60秒完全启动")
    print("5. 监控test节点显存使用60秒")
    print("6. 停止test节点，分析结果")
    
    input("\n按Enter键开始测试...")
    
    tester = GPUMemoryTester()
    tester.run_test()

if __name__ == "__main__":
    main()
