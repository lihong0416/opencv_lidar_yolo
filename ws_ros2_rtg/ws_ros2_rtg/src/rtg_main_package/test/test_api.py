from math import e
import threading
import time
from rtg_common_package.base.zmq_api_base import ZmqApiNodeBase
from rtg_common_package.data_objects.api_msg import ApiMsg, StopRtg, RtgAction
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.service.api_msg_service import ZmqTask
from rtg_dao_package.entity import ApiConfig
import rclpy
from rclpy.node import Node
import traceback
def test_a():
    assert 1+1==2

def test_api():
    test_json_str = '{"craneId": "656", "data": {"currentAction": {"action_index": 2, "action_mode": "auto", "action_type": 2, "object_height": 2.6, "supervise_wait_height":15.0, "truck_safety_height":15.0, "stack_safety_height":15.0,"spreader_size": "40f", "target_object_type": 1, "target_position": {"bay_no": "02", "bay_size": 0, "block": "Y1", "gantry_pos": 13.0, "hoist_height": 5.2, "position_type": 1, "row_no": "06", "tier_no": "02", "trolley_pos": 18.75}, "task_id": "17398434310720"}}, "msg_name": "MC101", "msg_uid": "650ec105-0e9b-4b5d-98cb-ab7be987528f", "receiver": "CT", "sender": "MC", "timestamp": 1739843489182}'

    class TApi(ZmqApiNodeBase):
        def __init__(self, api_config: ApiConfig):
            super().__init__(api_config, Node("test_api_node"))

        # @ZmqTask(name=ApiMsgNameEnum.MC102)
        # def do_something(self, msg: ApiMsg[StopRtg]):
        #     print(msg.model_dump_json())

        @ZmqTask(name=ApiMsgNameEnum.MC101)
        def do_something(self, msg: ApiMsg[RtgAction]):
            print(msg.model_dump_json())


    rclpy.init()
    try:
        test_msg = ApiMsg[RtgAction].model_validate_json(test_json_str)
        api_config = ApiConfig()
        api_config.zmq_bind_url = "tcp://127.0.0.1:8765"
        api_config.zmq_connect_url = "tcp://127.0.0.1:8765"
        api_config.recv_interval = 1  # ms

        api: TApi = TApi(api_config)
        test_thread = threading.Thread(target=api.start)
        test_thread.start()
        time.sleep(3)
        i = 1
        while i > 0:
            api.send_msg(test_msg)
            i -= 1
            time.sleep(0.005)

        time.sleep(10)
        api.close()
        test_thread.join()
    except Exception as e:
        traceback.print_exc()
