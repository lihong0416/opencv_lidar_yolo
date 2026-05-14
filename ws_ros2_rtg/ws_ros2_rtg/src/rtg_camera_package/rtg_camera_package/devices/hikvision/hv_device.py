import cv2
import numpy as np
from urllib.parse import quote

from rclpy import node
from HCNetSDK import *

from ..gstreamer_base import GstreamerRtspPlayer

from rtg_dao_package.entity import CameraConfig

from rtg_common_package.base.camera_base import FrameStruct


class HVDevice(GstreamerRtspPlayer):
    """
    海康威视网络相机类

    Args:
        config (CameraConfig): 相机配置对象.
    """

    def __init__(self, config: CameraConfig) -> None:
        try:
            super().__init__(
                config=config,
                rtsp_url=f"rtsp://{quote(config.username)}:{quote(config.password)}@{config.ip}:554/Streaming/Channels/101",
                logger=node.get_logger(f"hv_camera_{config.id}"),
            )

            # 获取NetSDK对象
            self.sdk: NetClient = NetClient()
            self.lUserId = -1
        except Exception as e:
            msg = f"Failed to initialize HVDevice{config.id}: {e}"
            self.record_exception(msg)
            raise e

    def login(self, ip: str, username: str, password: str, port: int = 8000) -> bool:
        """
        设备登录

        Args:
            ip (str): ip
            username (str): 用户名
            password (str): 密码
            port (int, optional): 端口号. Defaults to 8000.

        Returns:
            bool: 是否登录成功
        """
        self.lUserId, self.device_info = self.sdk.Login_V40(
            ip=ip,
            port=port,
            username=username,
            password=password,
        )

        if self.lUserId < 0:
            return False
        return True

    def logout(self) -> None:
        """
        设备登出
        """
        if self.lUserId >= 0:
            self.sdk.Logout(self.lUserId)

    def play(self) -> bool:
        """
        实时播放

        Returns:
            bool: 是否播放成功
        """
        # 获取播放句柄
        sucess, self.Port = self.sdk.GetPort()
        if not sucess:
            return False

        # 清空缓冲区
        self.sdk.ResetBuffer(self.Port)
        # 开始预览并且设置回调函数回调获取实时流数据
        self.funcRealDataCallBack_V30 = REALDATACALLBACK(self.__realdata_callback)
        preview_info = NET_DVR_PREVIEWINFO()
        preview_info.hPlayWnd = 0
        preview_info.lChannel = 1  # 通道号
        preview_info.dwStreamType = 0  # 主码流
        preview_info.dwLinkMode = 0  # 0:tcp, 1:udp, 3:muticast, 4:RTP / RTSP
        preview_info.bBlocked = 0  # 非阻塞取流
        preview_info.byProtoType = 0  # 私有协议
        self.lRealPlayHandle = self.sdk.RealPlay_V40(
            self.lUserId, self.funcRealDataCallBack_V30, preview_info
        )
        return self.lRealPlayHandle >= 0

    def stop(self) -> None:
        """
        播放停止
        """
        if self.lRealPlayHandle >= 0:
            self.sdk.StopRealPlay(self.lRealPlayHandle)
        if self.Port.value >= 0:
            self.sdk.Stop(self.Port)
            self.sdk.CloseStream(self.Port)
            self.sdk.FreePort(self.Port)


    def __realdata_callback(
        self, lPlayHandle, dwDataType, pBuffer, dwBufSize, pUser
    ) -> None:
        """
        码流回调函数
        """
        if dwDataType == RealDataType.NET_DVR_SYSHEAD:
            # 设置流播放模式
            self.sdk.SetStreamOpenMode(self.Port)
            # 打开码流，送入40字节系统头数据
            if self.sdk.OpenStream(self.Port, pBuffer, dwBufSize):
                # 设置解码回调，可以返回解码后YUV视频数据
                self.FuncDecCB = DECCBFUNWIN(self.__decode_callback)
                self.sdk.SetDecCallBackExMend(self.Port, self.FuncDecCB)
                # 开始解码播放
                if self.sdk.Play(self.Port):
                    self.logger.info("播放库播放成功")
                else:
                    self.logger.error("播放库播放失败")
            else:
                self.logger.error("播放库打开流失败")
        elif dwDataType == RealDataType.NET_DVR_STREAMDATA:
            self.sdk.InputData(self.Port, pBuffer, dwBufSize)
        else:
            self.logger.warning(f"其他数据,长度: {dwBufSize}")

    def __decode_callback(
        self, nPort, pBuf, nSize, pFrameInfo, nUser, nReserved2
    ) -> None:
        """
        解码回调函数
        """
        try:
            timestamp = self.sdk.GetSystemTime(self.Port)
            if pFrameInfo.contents.nType == 3:
                # 解码返回视频YUV数据
                self.skip_frame_count += 1
                if self.skip_frame_count >= self.skip_interval:
                    self.skip_frame_count = 0
                    self.__yuv2rgb4ffmpeg(pFrameInfo, pBuf, nSize, timestamp)
        except Exception as e:
            pass

    def __yuv2rgb4ffmpeg(self, pFrameInfo, pBuf, nSize, timestamp) -> None:
        width = pFrameInfo.contents.nWidth
        height = pFrameInfo.contents.nHeight
        pYUV = np.frombuffer(pBuf, dtype=np.uint8, count=nSize).reshape(
            (height + height // 2, width)
        )
        # frame_yuv = av.VideoFrame.from_ndarray(pYUV, format='yuv420p')
        # frame_yuv.to_rgb().to_ndarray()
        frame_rgb = cv2.cvtColor(pYUV, cv2.COLOR_YUV2RGB_I420)

        self.cache.append(
            FrameStruct(
                frame=frame_rgb,
                timestamp=timestamp,
            )
        )

    def get_parameter(self, param_name: str) -> str:
        # 获取设备参数
        # return self.sdk.GetDVRConfig
        return ""

    def set_parameter(self, param_name: str, param_value: str) -> None:
        # 设置设备参数
        # self.sdk.SetDVRConfig
        pass


    @property
    def is_logined(self) -> bool:
        # 是否连接
        return self.lUserId >= 0

 
    def __sdkCommandHandler(self, res: bool) -> None:
        if not res:
            err_code = self.sdk.GetLastError("sdk")
            msg = f"[海康相机SDK操作失败][id: {self.id}][ip: {self.ip}][ErrCode: {err_code}]"
            raise Exception(msg)
