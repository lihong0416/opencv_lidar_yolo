#!/usr/bin/env python3
"""
C8/C9/C22相机重连测试节点

功能：
1. 测试1：快速连续7次执行相机的【连接】->【关闭】操作
2. 测试2：并发同时执行7次相机的【连接】操作
3. 测试3：依次执行相机的【连接】操作（连接后都不断开），观察第几路之后设备就无法正常连接
4. 测试4：依次建立5个连接，正常情况下第5个应该连不上，然后关闭第1个连接，看第5个能否连接成功

使用方法：
- 测试1：ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 1
- 测试2：ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 2
- 测试3：ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 3
- 测试4：ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 4
- 测试C9：ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 1 --camera C9
- 测试C22：ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 1 --camera C22
"""

import argparse
import time
import threading
from threading import Event
from typing import Optional, List
from loguru import logger

import rclpy
from rclpy.node import Node

from rtg_camera_package.devices.camera_factory import CameraFactory
from rtg_dao_package.entity_manager import CameraDao
from rtg_dao_package.entity import CameraConfig
from rtg_common_package.base.camera_base import CameraBase


class C8C9ReconnectTestNode(Node):
    """C8/C9/C22相机重连测试节点"""
    
    # 相机名称到camera_id的映射
    CAMERA_ID_MAP = {
        "C8": 19,
        "C9": 20,
        "C22": 38
    }
    
    def __init__(self, test_mode: int = 1, camera_name: str = "C8"):
        super().__init__(f"c8c9_reconnect_test_node_{camera_name}")
        
        self.test_mode = test_mode
        self.camera_name = camera_name
        self.camera_id = self.CAMERA_ID_MAP.get(camera_name, 19)
        
        # 配置日志
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        logger.add(
            sink=f"./node_logs/C8C9ReconnectTest/{camera_name}_test_{test_mode}.log",
            format=log_format,
            rotation="1 day",
            retention="30 days",
            level="INFO"
        )
        
        self.logger = logger.bind(module=f"C8C9ReconnectTest_{camera_name}")
        self.logger.info(f"初始化测试节点: camera={camera_name}, camera_id={self.camera_id}, test_mode={test_mode}")
        
        # 获取相机配置
        self.camera_config: Optional[CameraConfig] = self._get_camera_config()
        if self.camera_config is None:
            raise ValueError(f"未找到相机配置: camera_id={self.camera_id}")
        
        self.logger.info(f"获取到相机配置: {self.camera_config.name}, ip={self.camera_config.ip}")
        
        # 存储已创建的相机实例（用于测试3）
        self.camera_instances: List[CameraBase] = []
        
        # 测试结果统计
        self.test_results = {
            "success_count": 0,
            "fail_count": 0,
            "details": []
        }
    
    def _get_camera_config(self) -> Optional[CameraConfig]:
        """获取相机配置"""
        try:
            camera_dao = CameraDao()
            config = camera_dao.get_by_id(self.camera_id)
            return config
        except Exception as e:
            self.logger.error(f"获取相机配置失败: {e}")
            return None
    
    def _create_camera_connection(self, instance_id: int = 0) -> tuple[bool, Optional[CameraBase], str]:
        """
        创建相机连接
        
        Args:
            instance_id: 实例ID（用于区分多个连接）
        
        Returns:
            (success, camera_instance, message)
        """
        try:
            start_time = time.time()
            self.logger.info(f"[实例{instance_id}] 开始创建相机连接...")
            
            # 创建相机实例
            camera = CameraFactory.Create(self.camera_config)
            if camera is None:
                error_msg = f"[实例{instance_id}] 创建相机实例失败"
                self.logger.error(error_msg)
                return False, None, error_msg
            
            # 初始化连接
            camera.init_unitl_success()
            
            # 打开并开始抓取
            camera.open()
            camera.start_grab()
            
            # 等待一小段时间确保连接稳定
            time.sleep(0.5)
            
            # 验证连接是否成功
            if camera.is_grabbing:
                elapsed_time = time.time() - start_time
                success_msg = f"[实例{instance_id}] 相机连接成功，耗时: {elapsed_time:.2f}秒"
                self.logger.info(success_msg)
                return True, camera, success_msg
            else:
                error_msg = f"[实例{instance_id}] 相机连接后未处于抓取状态"
                self.logger.error(error_msg)
                camera.close()
                return False, None, error_msg
                
        except Exception as e:
            error_msg = f"[实例{instance_id}] 创建相机连接异常: {e}"
            self.logger.error(error_msg)
            return False, None, error_msg
    
    def _close_camera_connection(self, camera: CameraBase, instance_id: int = 0) -> tuple[bool, str]:
        """
        关闭相机连接
        
        Args:
            camera: 相机实例
            instance_id: 实例ID
        
        Returns:
            (success, message)
        """
        try:
            start_time = time.time()
            self.logger.info(f"[实例{instance_id}] 开始关闭相机连接...")
            
            # 停止抓取
            try:
                if hasattr(camera, 'is_grabbing') and camera.is_grabbing:
                    camera.stop_grab()
            except Exception as e:
                self.logger.warning(f"[实例{instance_id}] 停止抓取时异常（可忽略）: {e}")
            
            # 关闭连接
            try:
                camera.close()
            except Exception as e:
                self.logger.warning(f"[实例{instance_id}] 关闭连接时异常（可忽略）: {e}")
            
            # 调用quit()确保完全释放资源
            try:
                if hasattr(camera, 'quit'):
                    camera.quit()
            except Exception as e:
                self.logger.warning(f"[实例{instance_id}] 调用quit时异常（可忽略）: {e}")
            
            # 等待资源释放
            time.sleep(0.2)
            
            elapsed_time = time.time() - start_time
            success_msg = f"[实例{instance_id}] 相机连接已关闭，耗时: {elapsed_time:.2f}秒"
            self.logger.info(success_msg)
            return True, success_msg
            
        except Exception as e:
            error_msg = f"[实例{instance_id}] 关闭相机连接异常: {e}"
            self.logger.error(error_msg)
            return False, error_msg
    
    def test_mode_1_sequential_reconnect(self):
        """
        测试1：快速连续7次执行相机的【连接】->【关闭】操作
        """
        self.logger.info("=" * 80)
        self.logger.info("开始测试1：快速连续7次连接->关闭操作")
        self.logger.info("=" * 80)
        
        test_count = 7
        self.test_results = {
            "success_count": 0,
            "fail_count": 0,
            "details": []
        }
        
        for i in range(1, test_count + 1):
            self.logger.info(f"\n--- 第 {i} 次连接测试 ---")
            
            # 创建连接
            success, camera, msg = self._create_camera_connection(instance_id=i)
            if success:
                self.test_results["success_count"] += 1
                self.test_results["details"].append({
                    "round": i,
                    "action": "connect",
                    "status": "success",
                    "message": msg
                })
                
                # 等待一小段时间
                time.sleep(0.3)
                
                # 关闭连接
                close_success, close_msg = self._close_camera_connection(camera, instance_id=i)
                if close_success:
                    self.test_results["details"].append({
                        "round": i,
                        "action": "disconnect",
                        "status": "success",
                        "message": close_msg
                    })
                else:
                    self.test_results["details"].append({
                        "round": i,
                        "action": "disconnect",
                        "status": "fail",
                        "message": close_msg
                    })
            else:
                self.test_results["fail_count"] += 1
                self.test_results["details"].append({
                    "round": i,
                    "action": "connect",
                    "status": "fail",
                    "message": msg
                })
            
            # 连接间隔（快速连续）
            time.sleep(0.1)
        
        # 输出测试结果
        self._print_test_results()
        
        # 验证第7次是否能正常连接
        # 查找最后一次连接操作的结果
        last_connect_result = None
        for detail in reversed(self.test_results["details"]):
            if detail.get("action") == "connect":
                last_connect_result = detail
                break
        
        if last_connect_result and last_connect_result["status"] == "fail":
            self.logger.warning(f"⚠️  测试1结果：第7次连接失败")
            self.logger.warning("建议：检查是否因为连续高频重连导致相机连接数没有及时释放")
        elif self.test_results["fail_count"] > 0:
            self.logger.warning(f"⚠️  测试1结果：有连接失败（失败次数: {self.test_results['fail_count']}）")
        else:
            self.logger.info("✅ 测试1结果：所有7次连接均成功")
    
    def test_mode_2_concurrent_connect(self):
        """
        测试2：并发同时执行7次相机的【连接】操作
        """
        self.logger.info("=" * 80)
        self.logger.info("开始测试2：并发同时执行7次连接操作")
        self.logger.info("=" * 80)
        
        test_count = 7
        self.test_results = {
            "success_count": 0,
            "fail_count": 0,
            "details": []
        }
        
        cameras: List[Optional[CameraBase]] = [None] * test_count
        threads: List[threading.Thread] = []
        results_lock = threading.Lock()
        
        def connect_thread(instance_id: int):
            """连接线程"""
            success, camera, msg = self._create_camera_connection(instance_id=instance_id)
            cameras[instance_id - 1] = camera
            
            with results_lock:
                if success:
                    self.test_results["success_count"] += 1
                    self.test_results["details"].append({
                        "instance_id": instance_id,
                        "status": "success",
                        "message": msg
                    })
                else:
                    self.test_results["fail_count"] += 1
                    self.test_results["details"].append({
                        "instance_id": instance_id,
                        "status": "fail",
                        "message": msg
                    })
        
        # 启动所有连接线程
        self.logger.info("同时启动7个连接线程...")
        for i in range(1, test_count + 1):
            thread = threading.Thread(target=connect_thread, args=(i,), daemon=True)
            threads.append(thread)
            thread.start()
        
        # 等待所有线程完成
        for thread in threads:
            thread.join(timeout=30)  # 最多等待30秒
        
        # 等待一段时间观察连接状态
        time.sleep(2)
        
        # 验证连接状态
        for i, camera in enumerate(cameras):
            if camera is not None and camera.is_grabbing:
                self.logger.info(f"[实例{i+1}] 连接仍然活跃")
            elif camera is not None:
                self.logger.warning(f"[实例{i+1}] 连接已断开")
        
        # 关闭所有连接
        self.logger.info("关闭所有连接...")
        for i, camera in enumerate(cameras):
            if camera is not None:
                try:
                    self._close_camera_connection(camera, instance_id=i+1)
                except Exception as e:
                    self.logger.error(f"[实例{i+1}] 关闭连接时发生异常: {e}")
        
        # 输出测试结果
        self._print_test_results()
        
        # 判断结果
        fail_count = self.test_results["fail_count"]
        success_count = self.test_results["success_count"]
        if fail_count > 2:
            self.logger.warning(f"⚠️  测试2结果：{fail_count}路连接失败（超过2路），确认高并发对相机连接有影响")
            self.logger.warning(f"   成功: {success_count}路, 失败: {fail_count}路")
        else:
            self.logger.info(f"✅ 测试2结果：{success_count}路连接成功，{fail_count}路失败")
            if fail_count > 0:
                self.logger.info("   失败数量未超过2路，高并发影响较小")
    
    def test_mode_3_sequential_keep_connected(self):
        """
        测试3：依次执行相机的【连接】操作（连接后都不断开），观察第几路之后设备就无法正常连接
        """
        self.logger.info("=" * 80)
        self.logger.info("开始测试3：依次执行连接操作（不断开）")
        self.logger.info("=" * 80)
        
        max_attempts = 20  # 最多尝试20次连接
        self.test_results = {
            "success_count": 0,
            "fail_count": 0,
            "details": []
        }
        
        for i in range(1, max_attempts + 1):
            self.logger.info(f"\n--- 第 {i} 次连接尝试（当前已保持 {len(self.camera_instances)} 个连接）---")
            
            # 创建连接
            success, camera, msg = self._create_camera_connection(instance_id=i)
            
            if success:
                self.camera_instances.append(camera)
                self.test_results["success_count"] += 1
                self.test_results["details"].append({
                    "round": i,
                    "status": "success",
                    "message": msg,
                    "total_connections": len(self.camera_instances)
                })
                self.logger.info(f"✅ 第 {i} 次连接成功，当前总连接数: {len(self.camera_instances)}")
            else:
                self.test_results["fail_count"] += 1
                self.test_results["details"].append({
                    "round": i,
                    "status": "fail",
                    "message": msg,
                    "total_connections": len(self.camera_instances)
                })
                self.logger.error(f"❌ 第 {i} 次连接失败，当前总连接数: {len(self.camera_instances)}")
                
                # 如果连续失败3次，停止测试
                if i >= 3 and all(d["status"] == "fail" for d in self.test_results["details"][-3:]):
                    self.logger.warning("连续3次连接失败，停止测试")
                    break
            
            # 连接间隔
            time.sleep(0.5)
        
        # 输出测试结果
        self._print_test_results()
        
        # 判断最大连接数
        max_connections = self.test_results["success_count"]
        first_fail_round = next(
            (d["round"] for d in self.test_results["details"] if d["status"] == "fail"),
            None
        )
        
        if first_fail_round:
            self.logger.warning(f"⚠️  测试3结果：第 {first_fail_round} 次连接开始失败，最大支持连接数: {max_connections}")
        else:
            self.logger.info(f"✅ 测试3结果：所有 {max_connections} 次连接均成功")
        
        # 关闭所有连接
        self.logger.info("关闭所有连接...")
        for i, camera in enumerate(self.camera_instances):
            self._close_camera_connection(camera, instance_id=i+1)
        self.camera_instances.clear()
    
    def test_mode_4_disconnect_and_reconnect(self):
        """
        测试4：依次建立5个连接（第5个通常连不上并会持续重试），然后关闭第1个连接，
        观察第5个是否在不做任何“重连”操作的情况下自动连上。
        用于验证断开连接后资源是否能正确释放，从而允许新的连接成功建立。
        """
        self.logger.info("=" * 80)
        self.logger.info("开始测试4：依次建立5个连接，关闭第1个后观察第5个是否自动连上")
        self.logger.info("=" * 80)
        
        target_connections = 5
        self.test_results = {
            "success_count": 0,
            "fail_count": 0,
            "details": []
        }

        def connect_until_grabbing(camera: CameraBase, instance_id: int, connected_evt: Event, cancel_evt: Event):
            """
            可取消的“自动重试连接”循环：
            - 第一次尝试 open/start_grab
            - 若未 grabbing，则每隔一段时间调用 camera.retry()
            - 抓取成功后设置 connected_evt 并退出线程
            """
            try:
                self.logger.info(f"[实例{instance_id}] 后台连接线程启动")
                try:
                    camera.open()
                    camera.start_grab()
                except Exception as e:
                    self.logger.warning(f"[实例{instance_id}] 首次启动抓取异常（将进入重试）: {e}")

                while not cancel_evt.is_set():
                    try:
                        if camera.is_grabbing:
                            connected_evt.set()
                            self.logger.info(f"[实例{instance_id}] 已进入抓取状态（connected）")
                            return
                    except Exception as e:
                        self.logger.warning(f"[实例{instance_id}] 检查抓取状态异常（将重试）: {e}")

                    # 重试
                    try:
                        camera.retry()
                    except Exception as e:
                        self.logger.warning(f"[实例{instance_id}] retry() 异常（继续重试）: {e}")

                    time.sleep(3.0)
            except Exception as e:
                self.logger.error(f"[实例{instance_id}] 后台连接线程异常退出: {e}")
            finally:
                if cancel_evt.is_set():
                    # 测试结束/取消时尽量释放资源
                    try:
                        self._close_camera_connection(camera, instance_id=instance_id)
                    except Exception:
                        pass
                    try:
                        if hasattr(camera, "quit"):
                            camera.quit()
                    except Exception:
                        pass
                self.logger.info(f"[实例{instance_id}] 后台连接线程结束")

        # 第一步：同步建立前4个连接（保持连接不关闭）
        self.logger.info(f"\n--- 第一步：依次建立前4个连接（不断开）---")
        self.camera_instances.clear()
        for i in range(1, 5):
            self.logger.info(f"\n--- 连接第 {i} 个 ---")
            success, camera, msg = self._create_camera_connection(instance_id=i)
            if not success or camera is None:
                self.test_results["fail_count"] += 1
                self.test_results["details"].append({
                    "step": "initial_connect",
                    "instance_id": i,
                    "status": "fail",
                    "message": msg,
                    "total_connections": len(self.camera_instances),
                })
                self.logger.error(f"❌ 第 {i} 个连接失败，停止测试4（后续步骤无意义）")
                self._print_test_results()
                return

            self.camera_instances.append(camera)
            self.test_results["success_count"] += 1
            self.test_results["details"].append({
                "step": "initial_connect",
                "instance_id": i,
                "status": "success",
                "message": msg,
                "total_connections": len(self.camera_instances),
            })
            time.sleep(0.5)

        self.logger.info(f"✅ 前4个连接已建立，当前总连接数: {len(self.camera_instances)}")

        # 第二步：创建第5个实例并在后台持续重试（不做任何“重连”操作）
        self.logger.info(f"\n--- 第二步：启动第5个连接（后台持续重试，不主动重连）---")
        camera5 = CameraFactory.Create(self.camera_config)
        if camera5 is None:
            self.logger.error("❌ 第5个实例创建失败，停止测试4")
            self.test_results["fail_count"] += 1
            self.test_results["details"].append({
                "step": "initial_connect",
                "instance_id": 5,
                "status": "fail",
                "message": "[实例5] 创建相机实例失败",
                "total_connections": len(self.camera_instances),
            })
            self._print_test_results()
            return

        evt5_connected = Event()
        evt5_cancel = Event()
        t5 = threading.Thread(
            target=connect_until_grabbing,
            args=(camera5, 5, evt5_connected, evt5_cancel),
            daemon=True,
        )
        t5.start()

        time.sleep(2.0)
        if evt5_connected.is_set():
            self.logger.warning("⚠️  第5个连接很快成功（设备可能支持>=5路连接），仍继续执行关闭第1个的验证")
            self.test_results["success_count"] += 1
            self.test_results["details"].append({
                "step": "initial_connect",
                "instance_id": 5,
                "status": "success",
                "message": "[实例5] 很快进入抓取状态（可能支持>=5路连接）",
                "total_connections": len(self.camera_instances) + 1,
            })
        else:
            self.logger.info("✅ 第5个当前未连接成功（符合预期，它会在后台持续重试）")
            self.test_results["fail_count"] += 1
            self.test_results["details"].append({
                "step": "initial_connect",
                "instance_id": 5,
                "status": "fail",
                "message": "[实例5] 2秒内未进入抓取状态（预期，后台持续重试中）",
                "total_connections": len(self.camera_instances),
            })

        # 第三步：关闭第1个连接，释放资源（关键步骤）
        self.logger.info(f"\n--- 第三步：关闭第1个连接，观察第5个是否自动连上 ---")
        camera1 = self.camera_instances[0]
        close_success, close_msg = self._close_camera_connection(camera1, instance_id=1)
        if close_success:
            self.camera_instances.pop(0)
            self.test_results["details"].append({
                "step": "disconnect",
                "instance_id": 1,
                "status": "success",
                "message": close_msg,
                "total_connections": len(self.camera_instances),
            })
            self.logger.info(f"✅ 第1个连接已关闭，当前总连接数: {len(self.camera_instances)}")
        else:
            self.test_results["details"].append({
                "step": "disconnect",
                "instance_id": 1,
                "status": "fail",
                "message": close_msg,
                "total_connections": len(self.camera_instances),
            })
            self.logger.warning("⚠️  第1个连接关闭失败，仍继续等待第5个是否会自动连上（可能影响结果）")

        # 给资源释放一点时间
        time.sleep(1.0)

        # 第四步：等待第5个自动进入抓取状态
        wait_timeout_sec = 30.0
        self.logger.info(f"等待第5个自动连上（最多 {wait_timeout_sec:.0f} 秒）...")
        ok5 = evt5_connected.wait(timeout=wait_timeout_sec)
        if ok5:
            self.logger.info("✅ 第5个在关闭第1个后自动连上（无需手动重连）")
            self.test_results["details"].append({
                "step": "auto_connect_after_disconnect",
                "instance_id": 5,
                "status": "success",
                "message": "[实例5] 关闭第1个后自动进入抓取状态",
                "total_connections": len(self.camera_instances) + 1,
            })
            # 加入列表，统一清理
            self.camera_instances.append(camera5)
        else:
            self.logger.warning("⚠️  第5个在关闭第1个后仍未连上（可能资源未释放或设备限制非简单“连接数”）")
            self.test_results["details"].append({
                "step": "auto_connect_after_disconnect",
                "instance_id": 5,
                "status": "fail",
                "message": f"[实例5] 关闭第1个后 {wait_timeout_sec:.0f} 秒内仍未进入抓取状态",
                "total_connections": len(self.camera_instances),
            })

        # 输出测试结果
        self._print_test_results()

        # 结束后台线程（若第5个未连接成功，需取消以便测试能退出）
        evt5_cancel.set()
        try:
            t5.join(timeout=2.0)
        except Exception:
            pass

        # 若第5个未加入 camera_instances，则这里补充释放（避免泄漏）
        if camera5 not in self.camera_instances:
            try:
                self._close_camera_connection(camera5, instance_id=5)
            except Exception:
                pass
            try:
                if hasattr(camera5, "quit"):
                    camera5.quit()
            except Exception:
                pass

        # 关闭所有连接（1~4 中剩余的 + 若第5个成功则也在列表内）
        self.logger.info("关闭所有连接...")
        for idx, camera in enumerate(self.camera_instances):
            self._close_camera_connection(camera, instance_id=idx + 1)
        self.camera_instances.clear()
    
    def _print_test_results(self):
        """打印测试结果"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("测试结果统计")
        self.logger.info("=" * 80)
        self.logger.info(f"成功次数: {self.test_results['success_count']}")
        self.logger.info(f"失败次数: {self.test_results['fail_count']}")
        self.logger.info("\n详细结果:")
        for detail in self.test_results["details"]:
            status_icon = "✅" if detail["status"] == "success" else "❌"
            self.logger.info(f"  {status_icon} {detail}")
        self.logger.info("=" * 80 + "\n")
    
    def run_test(self):
        """运行测试"""
        try:
            if self.test_mode == 1:
                self.test_mode_1_sequential_reconnect()
            elif self.test_mode == 2:
                self.test_mode_2_concurrent_connect()
            elif self.test_mode == 3:
                self.test_mode_3_sequential_keep_connected()
            elif self.test_mode == 4:
                self.test_mode_4_disconnect_and_reconnect()
            else:
                self.logger.error(f"无效的测试模式: {self.test_mode}")
        except KeyboardInterrupt:
            self.logger.info("测试被用户中断")
        except Exception as e:
            self.logger.error(f"测试执行异常: {e}", exc_info=True)
        finally:
            # 清理所有连接
            self.logger.info("清理所有连接...")
            for i, camera in enumerate(self.camera_instances):
                try:
                    self._close_camera_connection(camera, instance_id=i+1)
                except:
                    pass
            self.camera_instances.clear()


def main(args=None):
    """主函数"""
    parser = argparse.ArgumentParser(description="C8/C9相机重连测试节点")
    parser.add_argument(
        "--test-mode",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="测试模式: 1=快速连续重连, 2=并发连接, 3=依次连接不断开, 4=依次建立5个连接后关闭第1个，观察第5个是否自动连上"
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="C8",
        choices=["C8", "C9", "C22"],
        help="测试的相机: C8、C9或C22"
    )
    
    # 使用parse_known_args来处理ROS2的--ros-args参数
    rclpy.init(args=args)
    parsed_args, unknown = parser.parse_known_args(args=args)
    
    node = C8C9ReconnectTestNode(
        test_mode=parsed_args.test_mode,
        camera_name=parsed_args.camera
    )
    
    try:
        # 在单独的线程中运行测试
        test_thread = threading.Thread(target=node.run_test, daemon=True)
        test_thread.start()
        
        # 保持节点运行
        rclpy.spin(node)
        
        # 等待测试完成
        test_thread.join(timeout=300)  # 最多等待5分钟
        
    except KeyboardInterrupt:
        node.get_logger().info("节点被用户中断")
    except Exception as e:
        node.get_logger().error(f"节点运行异常: {e}")
    finally:
        # 清理资源
        try:
            # 关闭所有相机连接
            for i, camera in enumerate(node.camera_instances):
                try:
                    if camera is not None:
                        node._close_camera_connection(camera, instance_id=i+1)
                except:
                    pass
            node.camera_instances.clear()
        except:
            pass
        
        # 销毁节点
        try:
            node.destroy_node()
        except:
            pass
        
        # 关闭rclpy（避免重复关闭错误）
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except:
            pass


if __name__ == "__main__":
    main()
