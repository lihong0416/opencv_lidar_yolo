import time
from rtg_common_package.base.imu_base import ImuBase, ImuData
from rtg_dao_package.entity import ImuConfig
import serial
import struct


class AceinnaDevice(ImuBase):
    def __init__(self, config: ImuConfig):
        super().__init__(config)
        self.url = f"socket://{config.ip}:{str(config.port)}"
        self.ser: serial.Serial | None = None

    def calc_crc_ccitt(self, data: bytes) -> int:
        crc = 0x1D0F
        for b in data:
            crc ^= b << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    def read_packet(self, ser):
        # 搜索包头 (0x5555)
        while True:
            if ser.read(1) != b"\x55":
                continue
            if ser.read(1) != b"\x55":
                continue
            pkt_type = ser.read(2)
            pkt_type_val = int.from_bytes(pkt_type, "big")
            payload_len_byte = ser.read(1)

            payload_len = payload_len_byte[0]
            payload = ser.read(payload_len)

            crc_bytes = ser.read(2)

            # CRC校验（不包含包头，只包含类型+长度+payload）
            crc_data = pkt_type + payload_len_byte + payload
            crc_calc = self.calc_crc_ccitt(crc_data)
            crc_pkt = int.from_bytes(crc_bytes, "big")
            if crc_calc != crc_pkt:
                print(f"CRC校验失败: 计算={crc_calc:04X}, 包内={crc_pkt:04X}")
                continue
            return pkt_type_val, payload

    def parse_a2(self, payload):
        if len(payload) != 30:
            return None
        # >hhh hhh hhh hhh I H 完整解析
        fields = struct.unpack(">hhhhhhhhhhhhIH", payload)
        names = [
            "rollAngle",
            "pitchAngle",
            "yawAngleTrue",
            "xRateCorrected",
            "yRateCorrected",
            "zRateCorrected",
            "xAccel",
            "yAccel",
            "zAccel",
            "xRateTemp",
            "yRateTemp",
            "zRateTemp",
            "timeITOW",
            "BITstatus",
        ]
        vals = dict(zip(names, fields))
        # 缩放按手册
        scaled = ImuData(
            _roll_deg = vals["rollAngle"] * (360.0 / 65536),
            _pitch_deg = vals["pitchAngle"] * (360.0 / 65536),
            _yaw_deg = vals["yawAngleTrue"] * (360.0 / 65536),
            _xrate_deg_s = vals["xRateCorrected"] * (1260.0 / 65536),
            _yrate_deg_s = vals["yRateCorrected"] * (1260.0 / 65536),
            _zrate_deg_s = vals["zRateCorrected"] * (1260.0 / 65536),
            _xacc_g = vals["xAccel"] * (20.0 / 65536),
            _yacc_g = vals["yAccel"] * (20.0 / 65536),
            _zacc_g = vals["zAccel"] * (20.0 / 65536),
            _xgyro_temp_c = vals["xRateTemp"] * (200.0 / 65536),
            _ygyro_temp_c = vals["yRateTemp"] * (200.0 / 65536),
            _zgyro_temp_c = vals["zRateTemp"] * (200.0 / 65536),
        )
        return scaled

    def reconnect(self):
        while True:
            try:
                self.close()
                self.connect()
                break
            except Exception as e:
                print(f"IMU_{self.id} 重建连接失败：{e}]，{self.retry_timeout}秒后重试...")
                time.sleep(self.retry_timeout)


    def connect(self):
        if self.ser is not None:
            self.ser.close()

        self.ser = serial.serial_for_url(
            url=self.url,  # IP和端口
            baudrate=self.baudrate,  # 波特率
            bytesize=self.bytesize,  # 数据位
            stopbits=self.stopbits,  # 停止位
            # parity=self.parity,  # 校验位
            timeout=2,
        )
        print(f"IMU_{self.id}建立连接成功。")

    def close(self):
        if self.ser is not None:
            self.ser.close()
            self.ser = None

    def read_data(self) -> None | ImuData:
        try:
            pkt_type, payload = self.read_packet(self.ser)
            if pkt_type == 0x4132:  # A2类型包
                return self.parse_a2(payload)
            
            return None
        except (serial.SerialException, OSError) as e:
            print(f"[IMU_{self.id} 串口异常: {e}]，尝试重连...")
            self.reconnect()

        except (struct.error, ValueError, IndexError) as e:
            print(f"[IMU_{self.id} 数据解析错误: {e}]")
            return None

        except Exception as e:
            print(f"[IMU_{self.id} 未知异常: {e}]")
            self.reconnect

    @property
    def is_connected(self) -> bool:
        return self.ser is not None and self.ser.is_open
    