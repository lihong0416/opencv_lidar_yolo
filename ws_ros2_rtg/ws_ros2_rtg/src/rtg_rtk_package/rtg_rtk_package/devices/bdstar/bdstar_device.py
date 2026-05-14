import socket
import time
from rtg_common_package.base.rtk_base import RtkBase
from rtg_dao_package.entity import RtkConfig
import pynmea2


class BDStarDevice(RtkBase):
    def __init__(self, config: RtkConfig):
        super().__init__(config)
        self.tcp_client: socket.socket | None = None
        self.sock_file = None

    def reconnect(self):
        while True:
            try:
                self.close()
                self.connect()
                break
            except Exception as e:
                print(f"[RTK_{self.id} 重建连接失败：{e}]，{self.retry_timeout}秒后重试...")
                time.sleep(self.retry_timeout)

    def connect(self):
        if self.tcp_client is not None:
            self.tcp_client.close()

        self.tcp_client = socket.create_connection((self.ip, self.port), timeout=1)
        self.sock_file = self.tcp_client.makefile('r')
        print(f"RTK_{self.id}建立连接成功。")

    def close(self):
        if self.tcp_client is not None:
            self.tcp_client.close()
            self.sock_file = None
            self.tcp_client = None

    def read_data(self) -> None | pynmea2.QuerySentence:
        try:
            line = self.sock_file.readline()
            if not line:
                print("连接断开。")
                return None
            line: str = line.strip()
            data: pynmea2.QuerySentence = pynmea2.parse(line)
            # print(f"Received NMEA data: {data.sentence_type}\n")
            return data
                
        except Exception as e:
            print(f"RTK Socket error: {e}")
            self.reconnect()

    @property
    def is_connected(self) -> bool:
        return self.tcp_client is not None and self.tcp_client.fileno() != -1
