from typing import Optional
import cv2
import numpy as np
from algl_truck_detect_package.utils.common_util import is_out_camera_blind_spot
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
from algl_truck_detect_package.data_objects import (
    TruckDetectInput,
    TruckDetectOutput,
    TruckCarNumInput,
    TruckGuidPosResult,
)
from algl_truck_detect_package.utils.debug_util import det_debug_img_save
from rtg_algorithm_interfaces.msg import GuidTask
from sensor_device_interfaces.msg import PlcMsg
from rtg_common_package.base.process_base import AlglProcessContext, AlglProcessIOHelper
from ..processes.truck_detect_process import TruckDetectProcess as OriginalTruckDetectProcess


class TruckDetectProcess(OriginalTruckDetectProcess):
    def __init__(
        self,
        context: AlglProcessContext,
        car_num_process_io_helper: AlglProcessIOHelper[TruckCarNumInput],
        ALGL_CONFIG: AlglTruckDetectConfig,
    ):
        super().__init__(context, car_num_process_io_helper, ALGL_CONFIG)

    def run(self):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore
        self.v_out = cv2.VideoWriter(
            f"/home/dnt/ws_ros2_rtg/src/algl_truck_detect_package/test_videos/20260416/result/{self.process_id}_detect_test.mp4",
            fourcc,
            25,
            (
                (3530, 1525)
                if self.cid == "38"
                else (self.config.CAMERA_SHAPES[self.cid][1], self.config.CAMERA_SHAPES[self.cid][0])
            ),
        )
        super().run()
        self.v_out.release()

    def do_run(
        self, data: TruckDetectInput, frame: Optional[np.ndarray], context: Optional[dict], id: str
    ) -> Optional[TruckDetectOutput]:
        if frame is None:
            return None

        try:
            self._renew_result()

            img = self.image_process.rectify_frame(frame, id)
            obj_lst = self.guid_detector.infer([img])[0]
            if not obj_lst:
                return self._make_output()
            
            detect_service = self.detect_service
            det_res = self.det_res
            plc_info: PlcMsg = data.plc_info
            guid_task: GuidTask | None = data.guid_task

            detect_service.update_input(data)

            guid_pos: TruckGuidPosResult = detect_service.parsing_model_res(id, obj_lst)
            self.guid_pos = guid_pos

            detect_service.set_has_truck(id, guid_pos, det_res)

            if not det_res.has_truck:
                self.reset_stabilizer()
                return self._make_output()

            current_blind_spot_state = is_out_camera_blind_spot(plc_info, id)
            if current_blind_spot_state and not self.last_blind_spot_state:
                self.reset_stabilizer()
            self.last_blind_spot_state = current_blind_spot_state

            primary_truck = guid_pos.get_primary_part_position()
            if primary_truck is None:
                return self._make_output()

            update_status = {"truck_direction": False, "truck_type": False, "truck_load_state": False}

            detect_service.set_truck_direction(primary_truck, det_res)
            det_res.truck_direction, update_status["truck_direction"] = self.dir_stab.update_with_changed(det_res.truck_direction, data.last_direction)

            detect_service.detect_car_num(id, img, primary_truck, det_res.truck_direction.result)
            detect_service.set_truck_base_params(primary_truck, det_res)

            detect_service.set_truck_type(id, primary_truck, det_res)
            det_res.truck_type, update_status["truck_type"] = self.type_stab.update_with_changed(det_res.truck_type, data.last_truck_type)

            detect_service.set_load_state(id, primary_truck, det_res)
            det_res.truck_load_state, update_status["truck_load_state"] = self.load_stab.update_with_changed(det_res.truck_load_state, data.last_load_state)

            detect_service.set_f_r_info(primary_truck, det_res)
            detect_service.set_rad(primary_truck, det_res)
            detect_service.save_img_if_algl_res_update(id, img, det_res, update_status)

            self.safety_service.truck_safety_process(id, img, plc_info, det_res, guid_pos)

            if guid_task:
                self.guid_service.set_guid_res(primary_truck, self.guid_res, guid_task, det_res)

            return self._make_output()
        finally:
            if self.config.DEBUG:
                debug_img = det_debug_img_save(
                    img,
                    self.detect_polygon,
                    self.truck_polygon,
                    self.guid_pos or TruckGuidPosResult(),
                    self.guid_res,
                    self.class_colors,
                    id,
                    extra_text=f"det_res: \n{self.det_res.to_pretty_str()}\nguid_res: \n{self.guid_res}",
                    do_save=True,
                )
                if debug_img is not None:
                    self.v_out.write(debug_img)
