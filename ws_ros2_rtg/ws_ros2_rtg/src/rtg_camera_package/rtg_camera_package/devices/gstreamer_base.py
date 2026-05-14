from datetime import datetime
import threading
import time

import numpy as np
from rtg_common_package.base.camera_base import CameraBase, FrameStruct
from rtg_common_package.loggers.db_logger import Db_logger
from rtg_dao_package.entity import CameraConfig
from .camera_retry_queue import CameraRetryQueue

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib


class GstreamerRtspPlayer(CameraBase):
    def __init__(self, config: CameraConfig, rtsp_url: str, logger) -> None:
        super().__init__(config)
        self.logger = logger
        self.inited = False
        self._is_opened = False
        self.quited = False
        self.rtsp_url = rtsp_url
        # self.t = time.time()
        self.pipeline_str = (
            f"rtspsrc location={self.rtsp_url} latency=10 protocols=tcp do-rtsp-keep-alive=true do-rtcp=true retry=10000 ! "
            "rtph265depay ! h265parse ! nvh265dec ! "
            "queue max-size-buffers=1 leaky=downstream ! "  # 添加queue控制缓冲
            "cudaconvert cuda-device-id=0 ! video/x-raw(memory:CUDAMemory),format=BGR ! cudadownload ! appsink name=appsink"
        )
        self.pipeline = None
        self.loop = GLib.MainLoop()
        self.glib_thread = threading.Thread(
            name="glib_thread", target=self.loop.run, daemon=True
        )
        self.glib_thread.start()
        # 获取重连队列管理器（单例）
        self.retry_queue = CameraRetryQueue()
        # 用于跟踪是否正在初始化（区分初始化和重连）
        self._is_initializing = False
        # 用于取消定时器的ID
        self._retry_timeout_id = None

    def init_unitl_success(self) -> None:
        self._is_initializing = True
        try:
            while not self.is_grabbing:
                retry_success = self.retry()
                if retry_success:
                    # 连接成功，退出循环
                    break
                time.sleep(3)
            self.inited = True
        finally:
            self._is_initializing = False

    def open(self) -> None:
        if self._is_opened:
            self.close()
        self._is_opened = True

    def close(self) -> None:
        if not self.is_opened:
            return

        if self.is_grabbing:
            self.stop_grab()

        self.cache.clear()
        self.skip_frame_count = 0
        self._is_opened = False
        print(f"{self.__class__.__name__}{self.id} closed.")

    def get_parameter(self, param_name: str) -> str:
        pass

    def set_parameter(self, param_name: str, param_value: str) -> None:
        pass

    def start_grab(self) -> None:
        # 开始抓取
        if self.is_grabbing:
            self.stop_grab()

        try:
            self.cache.clear()
            self._read_rtsp_stream()
        except Exception as e:
            msg = f"{self.__class__.__name__}{self.id} Failed to start grab: {e}"
            self.record_exception(msg)

    def _read_rtsp_stream(self):
        Gst.init(None)
        # 创建管道  
        self.pipeline = Gst.parse_launch(self.pipeline_str)  

        # 获取 appsink 元素  
        appsink = self.pipeline.get_by_name("appsink")  
        appsink.set_property("emit-signals", True)  
        appsink.set_property("sync", False)  # 关键：关闭同步，减少延迟
        appsink.set_property("max-buffers", 1)  # 只保留1个缓冲区
        appsink.set_property("drop", True)  # 丢弃旧帧，确保获取最新帧
        appsink.connect("new-sample", self.on_new_sample)  

        bus = self.pipeline.get_bus()  
        bus.add_signal_watch()  
        bus.connect("message", self.on_message)

        # 启动管道  
        print("启动GStreamer管道")  
        self.pipeline.set_state(Gst.State.PLAYING)  
        time.sleep(0.1)


    def stop_grab(self) -> None:
        # 停止抓取
        # self.stop()\
        # if not self.is_grabbing:
        #     return
        
        print(f"{self.name}停止 GStreamer 管道")
        try:
            if self.pipeline:
                self.pipeline.set_state(Gst.State.NULL)
                self.pipeline.get_state(Gst.CLOCK_TIME_NONE)
                del self.pipeline
                self.pipeline = None
        except Exception as e:
            msg = f"HvDevice{self.id} Failed to stop grab: {e}"
            self.record_exception(msg)

    # @calc_exec_time()
    def on_new_sample(self, sink):  
        # print(f"{time.time()-self.t}")
        """Callback: 当 appsink 有新数据时被调用"""  
        # print(f"{self.ip} on_NEW_sample")
        # start = time.perf_counter()
        sample = sink.emit("pull-sample")  
        if not sample:  
            print("not sample")
            return Gst.FlowReturn.ERROR
        
        timestamp = datetime.now()
        buffer = sample.get_buffer()  

        # 将缓冲区数据转换为 numpy 数组  
        caps = sample.get_caps()  
        width = caps.get_structure(0).get_value("width")  
        height = caps.get_structure(0).get_value("height")  

        # 从缓冲区中提取数据  
        success, map_info = buffer.map(Gst.MapFlags.READ)  
        if not success:  
            print(f"{self.__class__.__name__}{self.id} 无法从缓冲区读取数据")  
            return Gst.FlowReturn.ERROR  

        # 转换为 numpy 数组 (RGB 格式)  
        frame = np.frombuffer(map_info.data, dtype=np.uint8).reshape((height, width, 3))  
        buffer.unmap(map_info)  

        self.cache.append(FrameStruct(
                frame=frame,
                timestamp=timestamp,
            ))
        # print(str(time.perf_counter()-start))
        # self.t = time.time()
        return Gst.FlowReturn.OK 

    def on_message(self, bus, message):  
        """监听 GStreamer 的 bus 消息"""  
        try:
            t = message.type  
            if t == Gst.MessageType.ERROR:  
                err, debug = message.parse_error()  
                self.record_exception(f"HvDevice{self.id} gst pipeline error: {err}, {debug}")  
                
                # self.pipeline.set_state(Gst.State.NULL)
                if self.inited and not self.is_retrying:
                    GLib.idle_add(self.gst_retry)
            elif t == Gst.MessageType.EOS:  
                self.record_exception(f"HvDevice{self.id} End of Stream")  
                # self.pipeline.set_state(Gst.State.NULL)
                if self.inited and not self.is_retrying:
                    GLib.idle_add(self.gst_retry)
        except Exception as e:
            print(f"{self.__class__.__name__}{self.id} on message unkonw error: {e}")

    def gst_retry(self):
        if self.quited:
            return False
        
        # 如果已经在重连中，跳过（避免重复触发）
        if self.is_retrying:
            return False
        
        # 如果已经在抓取且有数据，不需要重连
        if self.is_grabbing and len(self.cache) > 0:
            return False
        
        try:
            # retry() 现在返回重连是否成功
            retry_success = self.retry()
            
            if self.quited:
                return False
            
            # 如果重连成功，取消定时器，停止重试循环
            if retry_success:
                if self._retry_timeout_id is not None:
                    try:
                        GLib.source_remove(self._retry_timeout_id)
                    except:
                        pass
                    self._retry_timeout_id = None
                return False
            
            # 重连失败，继续等待重试（但确保只有一个定时器）
            if not self.is_retrying and self._retry_timeout_id is None:
                GLib.idle_add(self.timeout_retry)
        except Exception as e:
            if self.quited:
                return False
            self.record_exception(f"{self.__class__.__name__}{self.id} retry unkonw exception {e}")
            if not self.is_retrying and self._retry_timeout_id is None:
                GLib.idle_add(self.timeout_retry)
        finally:
            return False

    def timeout_retry(self):
        # 取消之前的定时器（如果存在）
        if self._retry_timeout_id is not None:
            try:
                GLib.source_remove(self._retry_timeout_id)
            except:
                pass
        
        # 设置新的定时器
        self._retry_timeout_id = GLib.timeout_add_seconds(self.retry_timeout, self.gst_retry)
        return False

    def get_frame(self) -> FrameStruct | None:
        return self.cache.popleft() if len(self.cache) > 0 else None

    @property
    def is_grabbing(self) -> bool:
        if self.pipeline:
            _, current_state, _ = self.pipeline.get_state(timeout=Gst.SECOND)
            if current_state == Gst.State.PLAYING:
                return True
        return False

    @property
    def is_opened(self) -> bool:
        return self._is_opened

    def retry(self) -> bool:
        """
        执行连接/重连
        
        Returns:
            bool: 连接是否成功（管道处于PLAYING状态且有实际数据流）
        """
        if self.is_retrying:
            return False
        
        # 如果已经在抓取且有数据，不需要连接
        if self.is_grabbing and len(self.cache) > 0:
            return True
        
        # 判断是初始化还是重连
        is_retry = self._is_initializing == False and self.inited
        action_text = "连接" if not is_retry else "重连"
        
        self.is_retrying = True
        if is_retry:
            self.retry_count += 1
            print(f"Start retry {self.__class__.__name__}{self.id}, count {self.retry_count}")
        else:
            print(f"Start connect {self.__class__.__name__}{self.id}")
        
        # 定义实际的连接函数
        def _do_connect():
            self.stop_grab()
            self.close()
            self.open()
            # 清空缓存，准备接收新数据
            self.cache.clear()
            self.start_grab()
            # 等待管道启动并稳定（给足够时间让管道状态变为PLAYING）
            time.sleep(1.0)
        
        try:
            # 使用队列机制，确保同一相机的多个节点依次连接
            # 超时时间设置为30秒，如果30秒内无法获取锁，说明其他节点正在连接
            success = self.retry_queue.enqueue_retry(
                camera_id=self.id,
                retry_func=_do_connect,
                timeout=30.0
            )
            if not success:
                print(f"Camera{self.id} {action_text}失败：无法获取连接锁或超时")
                return False
            
            # 连接完成后，检查管道状态和实际数据流
            # 等待足够时间让数据流开始
            max_wait_time = 3.0  # 最多等待3秒
            check_interval = 0.2  # 每0.2秒检查一次
            waited_time = 0.0
            
            while waited_time < max_wait_time:
                time.sleep(check_interval)
                waited_time += check_interval
                
                # 检查管道状态
                if not self.is_grabbing:
                    continue
                
                # 检查是否有实际数据帧（缓存中有新帧）
                if len(self.cache) > 0:
                    print(f"Camera{self.id} {action_text}成功，管道状态正常且有数据流")
                    return True
            
            # 超时后检查最终状态
            is_grabbing = self.is_grabbing
            has_frames = len(self.cache) > 0
            
            if is_grabbing and has_frames:
                print(f"Camera{self.id} {action_text}成功，管道状态正常且有数据流")
                return True
            elif is_grabbing:
                print(f"Camera{self.id} {action_text}后管道状态正常，但无数据流（等待{waited_time:.1f}秒）")
                return False
            else:
                print(f"Camera{self.id} {action_text}后管道状态异常，is_grabbing={is_grabbing}")
                return False
        except Exception as e:
            msg = f"Camera{self.id} {action_text} exception: {e}"
            self.record_exception(msg)
            return False
        finally:
            self.is_retrying = False
            if is_retry:
                print(f"Stop retry Camera{self.id}, count {self.retry_count}")
            else:
                print(f"Stop connect Camera{self.id}")

    def quit(self):
        self.quited = True
        self.close()
        # 取消重连定时器
        if self._retry_timeout_id is not None:
            try:
                GLib.source_remove(self._retry_timeout_id)
            except:
                pass
            self._retry_timeout_id = None
        # 清理该相机的锁文件（如果当前节点持有锁）
        try:
            self.retry_queue.cleanup(camera_id=self.id)
        except:
            pass
        if self.loop:
            GLib.idle_add(self.loop.quit)
        if self.glib_thread:
            self.glib_thread.join()
        self.loop = None
        self.glib_thread = None   


    def record_exception(self, msg: str):
        """记录异常信息到日志和数据库"""
        if hasattr(self, "logger"):
            self.logger.error(msg)
        print(msg)
        Db_logger.exception(msg, extra={"category": f"camera_{self.id}"})