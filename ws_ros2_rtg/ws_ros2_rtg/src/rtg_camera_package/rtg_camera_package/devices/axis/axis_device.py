import requests
from urllib.parse import quote
from requests.auth import HTTPDigestAuth
from rclpy import node
from ..gstreamer_base import GstreamerRtspPlayer
from rtg_dao_package.entity import CameraConfig
from rtg_dao_package.enums import CameraParameterEnum



class AxisDevice(GstreamerRtspPlayer):
    def __init__(self, config: CameraConfig):
        try:
            self.id = config.id
            self.http_url = f"http://{config.ip}"
            self.auth = HTTPDigestAuth(config.username, config.password)

            fps_param = next(
                filter(
                    lambda o: o.param == CameraParameterEnum.FPS, config.parameter_list
                ),
                None,
            )
            if fps_param is not None:
                self.fps = int(fps_param.value)
            else:
                self.fps = int(self.get_parameter(CameraParameterEnum.FPS.name))

            super().__init__(config=config,
                             rtsp_url=f"rtsp://{quote(config.username)}:{quote(config.password)}@{config.ip}:{config.port}/axis-media/media.amp?videocodec=h265&resolution=1920x1080&compression=10&fps={self.fps}",
                             logger=node.get_logger(f"axis_camera_{config.id}"))

            self.frame_time = 1.0 / self.fps
            print(self.frame_time)
        except Exception as e:
            msg = f"Failed to initialize AxisDevice{config.id}: {e}"
            self.record_exception(msg)
            raise e

    def get_parameter(self, param_name):
        match param_name:
            case CameraParameterEnum.FPS.name:
                param_name = "Image.I0.Stream.FPS"
        try:
            response = requests.get(
                f"{self.http_url}/axis-cgi/param.cgi?action=list&group={param_name}",
                auth=self.auth,
                timeout=5,
            )
            if response.status_code == 200:
                return response.text.split("=")[1]
            else:
                self.logger.error(
                    f"AxisDevice{self.id} Failed to get parameter {param_name}: HTTP {response.status_code}"
                )
        except Exception as e:
            msg = f"AxisDevice{self.id} Failed to get parameter {param_name}: {e}"
            self.record_exception(msg)
        return None

    def set_parameter(self, param_name, param_value):
        try:
            response = requests.get(
                f"{self.http_url}/axis-cgi/param.cgi?action=update&{param_name}={param_value}",
                auth=self.auth,
                timeout=5,
            )
            if response.status_code == 200:
                self.logger.info(f"Parameter {param_name} updated to {param_value}.")
            else:
                self.logger.error(
                    f"Failed to set parameter {param_name}: HTTP {response.status_code}"
                )
        except Exception as e:
            msg = f"AxisDevice{self.id} Failed to set parameter {param_name}: {e}"
            self.record_exception(msg)        
