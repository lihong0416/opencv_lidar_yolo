"""
海康威视视频/帧下载核心模块
支持两种下载模式：
1. 开始时间 + 帧数 + 间隔（从这个时间点开始，按间隔取对应数量的帧）
2. 开始时间 + 间隔 + 结束时间（按间隔下载整个时间段）
"""
import os
import time
import logging
from ctypes import *
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
import shutil
import cv2

# 配置海康威视SDK路径和DLL文件名称
SDK_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), './HCNetSDK'))
DLL_NAME = "HCNetSDK.dll"

# 加载DLL文件
try:
    HCNetSDK = windll.LoadLibrary(os.path.join(SDK_PATH, DLL_NAME))
except OSError as e:
    raise RuntimeError(f"加载DLL文件失败: {e}")

CHAN_MAP = {
    "652": "10.141.52.50",
    "653": "10.141.53.50",
    "654": "10.141.54.50",
    "655": "10.141.55.50",
}

# 设备序列号长度
SERIALNO_LEN = 48


class NET_DVR_DEVICEINFO_V30(Structure):
    _fields_ = [
        ("sSerialNumber", c_byte * SERIALNO_LEN),
        ("byAlarmInPortNum", c_byte),
        ("byAlarmOutPortNum", c_byte),
        ("byDiskNum", c_byte),
        ("byDVRType", c_byte),
        ("byChanNum", c_byte),
        ("byStartChan", c_byte),
        ("byAudioChanNum", c_byte),
        ("byIPChanNum", c_byte),
        ("byZeroChanNum", c_byte),
        ("byMainProto", c_byte),
        ("bySubProto", c_byte),
        ("bySupport", c_byte),
        ("bySupport1", c_byte),
        ("bySupport2", c_byte),
        ("wDevType", c_ushort),
        ("bySupport3", c_byte),
        ("byMultiStreamProto", c_byte),
        ("byStartDChan", c_byte),
        ("byStartDTalkChan", c_byte),
        ("byHighDChanNum", c_byte),
        ("bySupport4", c_byte),
        ("byLanguageType", c_byte),
        ("byVoiceInChanNum", c_byte),
        ("byStartVoiceInChanNo", c_byte),
        ("byRes3", c_byte * 2),
        ("byMirrorChanNum", c_byte),
        ("wStartMirrorChanNo", c_ushort),
        ("byRes2", c_byte * 2)
    ]


class NET_DVR_TIME(Structure):
    _fields_ = [
        ("dwYear", c_ulong),
        ("dwMonth", c_ulong),
        ("dwDay", c_ulong),
        ("dwHour", c_ulong),
        ("dwMinute", c_ulong),
        ("dwSecond", c_ulong),
    ]


def datetime_to_net_dvr_time(dt: datetime) -> NET_DVR_TIME:
    """将datetime转换为NET_DVR_TIME"""
    return NET_DVR_TIME(
        dwYear=dt.year,
        dwMonth=dt.month,
        dwDay=dt.day,
        dwHour=dt.hour,
        dwMinute=dt.minute,
        dwSecond=dt.second
    )


class HikvisionDownloader:
    """海康威视下载器"""
    
    def __init__(self, base_save_path: str = None, logger: logging.Logger = None):
        """
        初始化下载器
        
        Args:
            base_save_path: 基础保存路径，如果为None则使用默认路径
            logger: 日志记录器，如果为None则创建默认日志器
        """
        self.base_save_path = base_save_path or r"D:\Desktop\data"
        self.logger = logger or self._create_default_logger()
        self.lUserID = -1
        self.device_ip = None
        self.device_port = 8000
        self.username = "admin"
        self.password = "Tianji#HK2025"
        
        # 初始化SDK
        HCNetSDK.NET_DVR_Init()
        HCNetSDK.NET_DVR_SetConnectTime(2000, 1)
        HCNetSDK.NET_DVR_SetReconnect(10000, 1)
        self.logger.info("SDK初始化成功")
    
    def _create_default_logger(self) -> logging.Logger:
        """创建默认日志器"""
        logger = logging.getLogger("HikvisionDownloader")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger
    
    def login(self, rtg_no: str = None, device_ip: str = None) -> bool:
        """
        登录设备
        
        Args:
            rtg_no: RTG编号（如"652"），如果提供则从CHAN_MAP获取IP
            device_ip: 设备IP地址，如果rtg_no未提供则使用此参数
        
        Returns:
            是否登录成功
        """
        if rtg_no and rtg_no in CHAN_MAP:
            device_ip_str = CHAN_MAP[rtg_no]
            self.logger.info(f"RTG编号: {rtg_no}, IP: {device_ip_str}")
        elif device_ip:
            device_ip_str = device_ip
        else:
            self.logger.error("必须提供rtg_no或device_ip")
            return False
        
        self.device_ip = create_string_buffer(device_ip_str.encode())
        device_port = c_ushort(self.device_port)
        username = create_string_buffer(self.username.encode())
        password = create_string_buffer(self.password.encode())
        
        device_info = NET_DVR_DEVICEINFO_V30()
        self.lUserID = HCNetSDK.NET_DVR_Login_V30(
            self.device_ip, device_port, username, password, byref(device_info)
        )
        
        if self.lUserID < 0:
            error_code = HCNetSDK.NET_DVR_GetLastError()
            if self.lUserID == -7:
                self.logger.error("网络错误，无法登录")
            self.logger.error(f"登录失败，错误码: {error_code}")
            return False
        
        self.logger.info("登录成功")
        return True
    
    def logout(self):
        """登出设备"""
        if self.lUserID >= 0:
            HCNetSDK.NET_DVR_Logout(self.lUserID)
            self.lUserID = -1
            self.logger.info("已登出")
    
    def cleanup(self):
        """清理资源"""
        self.logout()
        HCNetSDK.NET_DVR_Cleanup()
        self.logger.info("SDK清理完成")
    
    def create_session_folder(self, session_name: str = None) -> str:
        """
        创建会话文件夹
        
        Args:
            session_name: 会话名称，如果为None则使用时间戳
        
        Returns:
            session_folder: 会话文件夹路径
        """
        if session_name is None:
            session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        session_folder = os.path.join(self.base_save_path, session_name)
        os.makedirs(session_folder, exist_ok=True)
        
        self.logger.info(f"会话文件夹已创建: {session_folder}")
        
        return session_folder
    
    def download_video(self, channel: int, start_time: datetime, end_time: datetime, 
                      save_path: str) -> str:
        """
        下载视频
        
        Args:
            channel: 通道号
            start_time: 开始时间
            end_time: 结束时间
            save_path: 保存路径
        
        Returns:
            下载的文件路径，失败返回None
        """
        filename = f"C{channel}_{start_time.strftime('%Y%m%d_%H%M%S')}_{end_time.strftime('%Y%m%d_%H%M%S')}.dav"
        filepath = os.path.join(save_path, filename)
        sSavedFileName = create_string_buffer(filepath.encode('utf-8'))
        
        self.logger.info(f"开始下载通道 {channel} 的视频: {start_time} -> {end_time}")
        
        start = datetime_to_net_dvr_time(start_time)
        end = datetime_to_net_dvr_time(end_time)
        
        # 开始下载
        download_handle = HCNetSDK.NET_DVR_GetFileByTime(
            self.lUserID, channel, byref(start), byref(end), sSavedFileName
        )
        if download_handle < 0:
            error_code = HCNetSDK.NET_DVR_GetLastError()
            self.logger.error(f"通道 {channel} 下载失败，错误码: {error_code}")
            return None
        
        # 启动下载
        NET_DVR_PLAYSTART = 1
        if not HCNetSDK.NET_DVR_PlayBackControl(download_handle, NET_DVR_PLAYSTART, 0, None):
            error_code = HCNetSDK.NET_DVR_GetLastError()
            self.logger.error(f"通道 {channel} 启动下载失败，错误码: {error_code}")
            HCNetSDK.NET_DVR_StopGetFile(download_handle)
            return None
        
        # 检查下载进度
        status = 0
        last_status = -1
        start_time_download = time.time()
        
        while status != 100 and status != -1:
            status = HCNetSDK.NET_DVR_GetDownloadPos(download_handle)
            if status != last_status:
                elapsed_time = time.time() - start_time_download
                if status > 0:
                    remaining_time = (elapsed_time / status) * (100 - status)
                    time_str = f"{int(remaining_time // 60)}分{int(remaining_time % 60)}秒"
                else:
                    time_str = "计算中..."
                
                self.logger.info(
                    f"通道 {channel} 下载进度: {status}% | "
                    f"已用时间: {int(elapsed_time // 60)}分{int(elapsed_time % 60)}秒 | "
                    f"预计剩余: {time_str}"
                )
                last_status = status
            
            time.sleep(1)
        
        # 关闭下载句柄
        HCNetSDK.NET_DVR_StopGetFile(download_handle)
        
        if status == 100:
            self.logger.info(f"通道 {channel} 下载完成: {filepath}")
            return filepath
        else:
            error_code = HCNetSDK.NET_DVR_GetLastError()
            self.logger.error(f"通道 {channel} 下载失败，错误码: {error_code}")
            return None
    
    def download_frame(self, channel: int, frame_time: datetime, save_path: str) -> str:
        """
        下载单个帧（通过下载短时间视频然后提取第一帧）
        
        Args:
            channel: 通道号
            frame_time: 帧时间
            save_path: 保存路径
        
        Returns:
            保存的图片路径，失败返回None
        """
        # 下载1秒的视频
        end_time = frame_time + timedelta(seconds=1)
        video_path = self.download_video(channel, frame_time, end_time, save_path)
        
        if not video_path or not os.path.exists(video_path):
            self.logger.error(f"无法下载视频以提取帧: {frame_time}")
            return None
        
        # 提取第一帧 - 尝试多种方法
        frame = None
        
        # 方法1: 使用OpenCV
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                self.logger.debug(f"使用OpenCV成功提取帧: {video_path}")
        
        # 方法2: 如果OpenCV失败，尝试使用ffmpeg（如果可用）
        if frame is None:
            try:
                import subprocess
                import tempfile
                # 使用ffmpeg提取第一帧
                temp_jpg = os.path.join(save_path, f"temp_{int(time.time())}.jpg")
                cmd = [
                    'ffmpeg', '-i', video_path,
                    '-vframes', '1',
                    '-q:v', '2',
                    '-y', temp_jpg
                ]
                result = subprocess.run(cmd, capture_output=True, timeout=10)
                if result.returncode == 0 and os.path.exists(temp_jpg):
                    frame = cv2.imread(temp_jpg)
                    if frame is not None:
                        os.remove(temp_jpg)
                        self.logger.debug(f"使用ffmpeg成功提取帧: {video_path}")
            except Exception as e:
                self.logger.debug(f"ffmpeg提取失败: {e}")
        
        if frame is None:
            self.logger.warning(f"无法从视频中提取帧: {video_path}，将保留视频文件")
            # 保留视频文件，不删除
            return None
        
        # 保存帧
        frame_filename = f"C{channel}_{frame_time.strftime('%Y%m%d_%H%M%S')}.jpg"
        frame_path = os.path.join(save_path, frame_filename)
        cv2.imwrite(frame_path, frame)
        
        # 删除临时视频文件（只有成功提取后才删除）
        try:
            os.remove(video_path)
            self.logger.info(f"帧已保存: {frame_path}")
        except Exception as e:
            self.logger.warning(f"删除临时视频文件失败: {e}")
        
        return frame_path
    
    def download_videos_by_mode1(self, channels: list, start_time: datetime, 
                                 frame_count: int, interval_seconds: float,
                                 session_folder: str, download_type: str = "video") -> list:
        """
        模式1：开始时间 + 帧数 + 间隔
        
        Args:
            channels: 通道号列表
            start_time: 开始时间
            frame_count: 要下载的帧数
            interval_seconds: 时间间隔（秒）
            session_folder: 会话文件夹
            download_type: 下载类型，"video"或"frame"
        
        Returns:
            下载的文件路径列表
        """
        self.logger.info(
            f"模式1: 开始时间={start_time}, 帧数={frame_count}, "
            f"间隔={interval_seconds}秒, 类型={download_type}"
        )
        
        downloaded_files = []
        current_time = start_time
        
        for i in range(frame_count):
            for channel in channels:
                if download_type == "video":
                    # 下载视频（1秒）
                    end_time = current_time + timedelta(seconds=1)
                    filepath = self.download_video(channel, current_time, end_time, session_folder)
                else:
                    # 下载帧
                    filepath = self.download_frame(channel, current_time, session_folder)
                
                if filepath:
                    downloaded_files.append(filepath)
            
            current_time += timedelta(seconds=interval_seconds)
        
        return downloaded_files
    
    def download_videos_by_mode2(self, channels: list, start_time: datetime,
                                 end_time: datetime, interval_seconds: float,
                                 session_folder: str, download_type: str = "video") -> list:
        """
        模式2：开始时间 + 间隔 + 结束时间
        
        Args:
            channels: 通道号列表
            start_time: 开始时间
            end_time: 结束时间
            interval_seconds: 时间间隔（秒）
            session_folder: 会话文件夹
            download_type: 下载类型，"video"或"frame"
        
        Returns:
            下载的文件路径列表
        """
        self.logger.info(
            f"模式2: 开始时间={start_time}, 结束时间={end_time}, "
            f"间隔={interval_seconds}秒, 类型={download_type}"
        )
        
        downloaded_files = []
        current_time = start_time
        
        while current_time < end_time:
            next_time = min(current_time + timedelta(seconds=interval_seconds), end_time)
            
            for channel in channels:
                if download_type == "video":
                    filepath = self.download_video(channel, current_time, next_time, session_folder)
                else:  # frame
                    filepath = self.download_frame(channel, current_time, session_folder)
                
                if filepath:
                    downloaded_files.append(filepath)
            
            current_time = next_time
        
        return downloaded_files
    
    def organize_files(self, folder_path: str):
        """整理文件到子文件夹"""
        if not os.path.exists(folder_path):
            return
        
        dav_files = [f for f in os.listdir(folder_path) if f.endswith('.dav') and '_' in f]
        jpg_files = [f for f in os.listdir(folder_path) if f.endswith('.jpg')]
        
        if not dav_files and not jpg_files:
            return
        
        # 整理DAV文件
        categories = {}
        for filename in dav_files:
            prefix = filename.split('_')[0]
            if prefix not in categories:
                subfolder = os.path.join(folder_path, prefix)
                os.makedirs(subfolder, exist_ok=True)
                categories[prefix] = subfolder
            
            src_path = os.path.join(folder_path, filename)
            dst_path = os.path.join(categories[prefix], filename)
            shutil.move(src_path, dst_path)
            self.logger.info(f"已移动: {filename} -> {prefix}/")
        
        # 整理JPG文件
        if jpg_files:
            jpg_folder = os.path.join(folder_path, "frames")
            os.makedirs(jpg_folder, exist_ok=True)
            for filename in jpg_files:
                src_path = os.path.join(folder_path, filename)
                dst_path = os.path.join(jpg_folder, filename)
                shutil.move(src_path, dst_path)
                self.logger.info(f"已移动: {filename} -> frames/")
        
        self.logger.info(f"文件整理完成: {len(dav_files)} 个视频文件, {len(jpg_files)} 个图片文件")
