import datetime
import threading
import time

from click import confirm
from rtg_common_package.base.zmq_api_base import ZmqApiNodeBaseWithHeartbeat
from rtg_common_package.data_objects.api_msg import *
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.data_objects.enums.rtg_enum import (
    ActionModeEnum,
    ContainerSize,
    CtrlCommandEnum,
    CtrlExceptionCodeEnum,
    RtgActionStatusEnum,
    RtgMoveStepEnum,
)
# from rtg_common_package.loggers.db_logger import Api_msg_recorder, Db_handler
from rtg_common_package.service.api_msg_service import ZmqTask
from rtg_dao_package.entity import ApiConfig
import rclpy
from rclpy.node import Node


def test_ct_api():
    rclpy.init()

    class CtCommunicationTestApi(ZmqApiNodeBaseWithHeartbeat):
        def __init__(self, api_config: ApiConfig):
            super().__init__(api_config, Node("test_api_node"))

        @ZmqTask(name=ApiMsgNameEnum.MC001)
        def exec_mc001(self, msg: ApiMsg[PlcRtgStatus]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

        @ZmqTask(name=ApiMsgNameEnum.MC101)
        def exec_mc101(self, msg: ApiMsg[RtgAction]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

        @ZmqTask(name=ApiMsgNameEnum.MC102)
        def exec_mc102(self, msg: ApiMsg[StopRtg]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC104)
        def exec_mc104(self, msg: ApiMsg[WorkMode]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None
            self.work_mode = msg.data
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC105)
        def exec_mc105(self, msg: ApiMsg[None]):
            pass
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")

        @ZmqTask(name=ApiMsgNameEnum.MC113)
        def exec_mc113(self, msg: ApiMsg[WorkArea]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

        @ZmqTask(name=ApiMsgNameEnum.MC114)
        def exec_mc114(self, msg: ApiMsg[ForceGuide]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

        @ZmqTask(name=ApiMsgNameEnum.MC115)
        def exec_mc115(self, msg: ApiMsg[MonitorConfirm]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

        @ZmqTask(name=ApiMsgNameEnum.MC116)
        def exec_mc116(self, msg: ApiMsg[AutoAlignment]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

        def send_ct001(self):
            data = CmdSet(cmd=CtrlCommandEnum.HOIST_VEL.value, value=5)
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.CT001,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)
            self.msg_cache.set_ct_msg(send_msg)

        def send_ct002(self, current_action: CurrentAction, state: RtgActionStatusEnum, step:Optional[RtgMoveStepEnum]=None):
            data = ActionStatus(
                task_id=current_action.task_id,
                action_index=current_action.action_index,
                state=state.value,
                move_step=step.value if step else None,
                repeat_landing_times=current_action.max_repeat_landing_times,
            )
            resp_msg: ApiMsg[ActionStatus] = self.create_send_msg(
                ApiMsgNameEnum.CT002, self.default_receiver, data
            )

            self.send_msg(resp_msg)
            self.msg_cache.set_ct_msg(resp_msg)

        def send_ct003(self, task_id:str):
            data = ModeSwitchRequest(
                task_id=task_id,
                request_mode=ActionModeEnum.MANUAL.value,
                request_reason="Test"
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.CT003,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)
            self.msg_cache.set_ct_msg(send_msg)

        def send_ct004(self):
            """
            ct_004:
            """

            data = ControlModuleStatus(
                spreader_move_mode=0,
                work_state=WorkStateEnum.NORMAL.value,
                block="",
                gantry_move_supervise_mode=0,
                otk_operation_mode=0,
                itk_operation_mode=0,
                is_running_action=False,
                is_running_auto_alignment=False,
                alignment_type=0,
                alignment_state=0,
                is_running_auto_steering=False,
            )
            wait_send_msg = self.create_send_msg(
                msg_name=ApiMsgNameEnum.CT004, receiver=self.default_receiver, data=data
            )

            self.send_msg(wait_send_msg)
            self.msg_cache.set_ct_msg(wait_send_msg)


        def send_ct007(self):
            data = RtgCtException(
                exception_code=CtrlExceptionCodeEnum.TEST_EXCEP_CODE.value,
                detail="Test Exception",
                happen_time=int(time.time()),
                has_solved=True,
                solve_time=int(time.time())
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.CT007,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)
            self.msg_cache.set_ct_msg(send_msg)

    api_config = ApiConfig()
    api_config.zmq_bind_url = "tcp://127.0.0.1:9002"
    api_config.zmq_connect_url = "tcp://10.142.52.1:9001"
    api_config.zmq_boardcast_pub_url = "tcp://10.142.52.1:9000"
    api_config.default_receiver = "MC"
    api_config.crane_id = "TT652"
    api_config.sender_name = "CT"
    api_config.name = "McCommunicationTestApi"
    api_config.id = 1
    api_config.recv_interval = 1  # ms

    api: CtCommunicationTestApi = CtCommunicationTestApi(api_config)
    test_thread = threading.Thread(target=api.start)
    test_thread.start()

    try:
        while True:
            input_str = str(input("请输入要发送的消息名，输入exit终止："))
            if input_str == "exit":
                break
            func = getattr(api, f"send_{input_str}", None)
            if func:
                func()
            else:
                print("消息名不存在")
    finally:
        api.close()


def test_vi_api():
    class ViCommunicationTestApi(ZmqApiNodeBaseWithHeartbeat):
        def __init__(self, api_config: ApiConfig):
            super().__init__(api_config, Node("test_api_node"))
            self.recv_count = 0

        @ZmqTask(name=ApiMsgNameEnum.MC001)
        def exec_mc001(self, msg: ApiMsg[PlcRtgStatus]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC201)
        def exec_mc201(self, msg: ApiMsg[None]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is None

            self.send_vi001()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC202)
        def exec_mc202(self, msg: ApiMsg[QueryTruckLaneResult]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.send_vi002()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC203)
        def exec_mc203(self, msg: ApiMsg[StartTruckRecognition]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.send_vi002()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC204)
        def exec_mc204(self, msg: ApiMsg[EndTruckRecognition]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.send_vi002()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC301)
        def exec_mc301(self, msg: ApiMsg[GuideMission]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.send_vi007()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC302)
        def exec_mc302(self, msg: ApiMsg[EndGuideMission]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.send_vi007()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC303)
        def exec_mc303(self, msg: ApiMsg[QueryGuideStatus]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.send_vi007()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC304)
        def exec_mc304(self, msg: ApiMsg[QueryTruckContainerPosition]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.send_vi008()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC306)
        def exec_mc306(self, msg: ApiMsg[AreaSafetyConfig]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is not None

            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC308)
        def exec_mc308(self, msg: ApiMsg[None]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is None

            self.send_vi014()
            self.recv_count += 1

        @ZmqTask(name=ApiMsgNameEnum.MC309)
        def exec_mc309(self, msg: ApiMsg[None]):
            # print(f"{msg.msg_name.name}: {msg.model_dump_json()}")
            assert msg.data is None

            self.send_vi012()
            self.recv_count += 1

        def send_vi001(self):
            data = ContainerRecognizeResult(
                has_container=True,
                container_code="test_code",
                container_size=ContainerSize.SIZE_20,
                recognize_details={
                    "test": RecognizeResult(
                        item="",
                        state=0,
                        confident=0.0,
                        result="",
                        images=[ImageData(
                            image="",
                            datetime=int(time.time())
                        )])
                    
                },
                update_version=0
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI001,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi002(self):
            data = TruckRecognizeResult(
                lane_id="L1",
                tracking_id="track_001",
                has_truck=True,
                truck_id="TRUCK123",
                truck_type="ITK",
                truck_direction="left",
                recognize_details={},
                truck_load_state="100",
                container_on_truck_front=ContainerRecognizeResult(
                    has_container=True,
                    container_code="CONT1234567",
                    container_size=ContainerSize.SIZE_20,
                    recognize_details={},
                    update_version=1
                ),
                container_on_truck_center=ContainerRecognizeResult(
                    has_container=False,
                    container_code="",
                    container_size=0,
                    recognize_details={},
                    update_version=0
                ),
                container_on_truck_rear=ContainerRecognizeResult(
                    has_container=False,
                    container_code="",
                    container_size=0,
                    recognize_details={},
                    update_version=0
                )
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI002,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi003(self):
            data = RtgViException(
                exception_code="E001",
                detail="测试异常",
                happen_time=int(time.time() * 1000),
                has_solved=False,
                solve_time=0
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI003,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi004(self):
            data = SpreaderPositionStatus(
                has_spreader=True,
                spreader_x=1.0,
                spreader_y=2.0,
                spreader_z=3.0,
                spreader_theta=0.1,
                spreader_zeta=0.2,
                spreader_roll=0.0,
                spreader_pitch=0.0
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI004,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi007(self):
            data = GuideStatus(
                lane_id="L1",
                state=1,
                truck_distance=5.5,
                truck_move_direction=1,
                has_truck=1
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI007,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi008(self):
            data = TruckContainerPosition(
                lane_id="L1",
                has_truck=True,
                truck_x=10.0,
                truck_y=20.0,
                truck_z=3.5,
                truck_t=0.0,
                container_count=1,
                container1_x=10.5,
                container1_y=20.5,
                container1_z=4.0,
                container1_size=ContainerSize.SIZE_20,
                container1_t=0.0,
                container2_x=0.0,
                container2_y=0.0,
                container2_z=0.0,
                container2_size=0,
                container2_t=0.0,
                container_gap=0.0,
                container_height_not_equal=False,
                truck_direction="left"
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI008,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi009(self):
            object = ObjectInfo(
                object_type= 'person',
                position_x= 4.5,
                position_y=16.5,
                confidence=0.8,
                in_zone1=False,
                in_zone2=False,
            )
            data = SafetyDetectionResult(
                area_code=2,
                cam_code_list=["CAM01"],
                has_object=False,
                has_person=False,
                object_distance=16.5,
                object_list=[object, ],
                state=1,
                
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI009,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

            object = ObjectInfo(
                object_type= 'person',
                position_x= 4.5,
                position_y=16.5,
                confidence=0.8,
                in_zone1=False,
                in_zone2=False,
            )
            data = SafetyDetectionResult(
                area_code=4,
                cam_code_list=["CAM01"],
                has_object=False,
                has_person=False,
                object_distance=16.5,
                object_list=[object, ],
                state=1,
                
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI009,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)
            # object = ObjectInfo(
            #     object_type= 'person',
            #     position_x= 4.5,
            #     position_y=5.5,
            #     confidence=0.8,
            #     in_zone1=True,
            #     in_zone2=False,
            # )
            # data = SafetyDetectionResult(
            #     area_code=3,
            #     cam_code_list=["CAM01"],
            #     has_object=True,
            #     has_person=True,
            #     object_distance=4.5,
            #     object_list=[object, ],
            #     state=1,
                
            # )
            # send_msg = self.create_send_msg(
            #     ApiMsgNameEnum.VI009,
            #     self.default_receiver,
            #     data
            # )
            # self.send_msg(send_msg)

            # object = ObjectInfo(
            #     object_type= 'person',
            #     position_x= 5.5,
            #     position_y=5.5,
            #     confidence=0.8,
            #     in_zone1=False,
            #     in_zone2=True,
            # )
            # data = SafetyDetectionResult(
            #     area_code=2,
            #     cam_code_list=["CAM01"],
            #     has_object=True,
            #     has_person=True,
            #     object_distance=5.5,
            #     object_list=[object, ],
            #     state=1,
                
            # )
            # send_msg = self.create_send_msg(
            #     ApiMsgNameEnum.VI009,
            #     self.default_receiver,
            #     data
            # )
            # self.send_msg(send_msg)
            # object = ObjectInfo(
            #     object_type= 'person',
            #     position_x= 5.5,
            #     position_y=5.5,
            #     confidence=0.8,
            #     in_zone1=False,
            #     in_zone2=True,
            # )
            # data = SafetyDetectionResult(
            #     area_code=4,
            #     cam_code_list=["CAM01"],
            #     has_object=True,
            #     has_person=True,
            #     object_distance=5.5,
            #     object_list=[object, ],
            #     state=1,
                
            # )
            # send_msg = self.create_send_msg(
            #     ApiMsgNameEnum.VI009,
            #     self.default_receiver,
            #     data
            # )
            # self.send_msg(send_msg)

        def send_vi012(self):
            slot1 = SlotScanResult(
                row_index= 1,
                container_size="",
                tier=0,
                target_object_height=0.0,
                adjacent_left_object_height=0.0,
                adjacent_right_object_height=0.0,
                container_pos=[0.0, 3.4, 0.0],
                top_container_detect_state=1,
                top_container_type=0,
                state=1,
            )
            slot2 = SlotScanResult(
                row_index= 2,
                container_size="",
                tier=0,
                target_object_height=0.0,
                adjacent_left_object_height=0.0,
                adjacent_right_object_height=0.0,
                container_pos=[0.0, 6.31, 0.0],
                top_container_detect_state=1,
                top_container_type=0,
                state=1,
            )
            slot3 = SlotScanResult(
                row_index= 3,
                container_size="",
                tier=0,
                target_object_height=0.0,
                adjacent_left_object_height=0.0,
                adjacent_right_object_height=0.0,
                container_pos=[0.0, 9.25, 0.0],
                top_container_detect_state=1,
                top_container_type=0,
                state=1,
            )
            slot4 = SlotScanResult(
                row_index= 4,
                container_size="",
                tier=1,
                target_object_height=2.6,
                adjacent_left_object_height=0.0,
                adjacent_right_object_height=0.0,
                container_pos=[0.0, 12.0, 2.6],
                top_container_detect_state=1,
                top_container_type=0,
                state=1,
            )
            slot5 = SlotScanResult(
                row_index= 5,
                container_size="",
                tier=1,
                target_object_height=2.9,
                adjacent_left_object_height=0.0,
                adjacent_right_object_height=0.0,
                container_pos=[0.0, 15.0, 2.9],
                top_container_detect_state=1,
                top_container_type=0,
                state=1,
            )
            slot6 = SlotScanResult(
                row_index= 6,
                container_size="",
                tier=0,
                target_object_height=0.0,
                adjacent_left_object_height=0.0,
                adjacent_right_object_height=0.0,
                container_pos=[0.0, 17.8, 0.0],
                top_container_detect_state=1,
                top_container_type=0,
                state=1,
            )
# 2 | 6.31 
# 3 | 9.254 
# 4 | 12 
# 5 | 15 
# 6 | 17.8 
            data = BayScanResult(
                bay_no="B01",
                gantry_pos=90.08,
                block="Y1",
                top_object_height=2.9,
                adjacent_top_object_height=2.9,
                bay_profile=[slot1, slot2, slot3, slot4, slot5, slot6],
                bay_size=ContainerSize.SIZE_40
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI012,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi013(self):
            data = GantryPositionData(
                block="Y1",
                bay_no="B01",
                bay_size=ContainerSize.SIZE_20,
                gantry_pos=100.0,
                gps_position=[22.1, 113.5],
                gantry_deviation=5,
                gantry_angle=0.01,
                gps_state=1
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI013,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi014(self):
            data = SafetyConfig(
                area_code=1,
                zone_1_area=[0.0, 1.0, 2.0],
                zone_2_area=[3.0, 4.0, 5.0]
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI014,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)

        def send_vi015(self):
            data = SafetyAlarmStatus(
                anti_truck_lift=0,
                anti_truck_cabin_smash=0,
                spreader_posture_exception=0,
                spreader_container_posture_exception=0,
                anti_truck_container_smash=0,
                stack_container_collision_bay=0,
                stack_container_collision_row=0,
                seven_tier_alarm=0,
                truck_lane_human_alarm=0,
                stack_human_alarm=0,
                gantry_1_human_alarm=0,
                gantry_2_human_alarm=0,
                gantry_3_human_alarm=0,
                gantry_4_human_alarm=0,
                eRoom_outSide_human_alarm=0,
                gantry_out_track=0,
                key_camera_disconnect=[],
                key_camera_quality_bad=[],
                key_lidar_disconnect=[],
                key_lidar_quality_bad=[],
                plc_data_lost=0
            )
            send_msg = self.create_send_msg(
                ApiMsgNameEnum.VI015,
                self.default_receiver,
                data
            )
            self.send_msg(send_msg)





    rclpy.init()

    api_config = ApiConfig()
    api_config.zmq_bind_url = "tcp://*:9004"
    api_config.zmq_connect_url = "tcp://10.142.52.1:9003"
    api_config.zmq_boardcast_pub_url = "tcp://10.142.52.1:9000"
    api_config.default_receiver = "MC"
    api_config.crane_id = "TT652"
    api_config.sender_name = "VI"
    api_config.name = "ViCommunicationTestApi"
    api_config.id = 1
    api_config.recv_interval = 1  # ms

    api: ViCommunicationTestApi = ViCommunicationTestApi(api_config)
    test_thread = threading.Thread(name="test_thread", target=api.start)
    test_thread.start()

    try:
        while True:
            input_str = str(input("请输入要发送的消息名，输入exit终止："))
            if input_str == "exit":
                break
            func = getattr(api, f"send_{input_str}", None)
            if func:
                func()
            else:
                print("消息名不存在")
    finally:
        api.close()
