from typing import Optional
import cv2
import numpy as np
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
from algl_truck_detect_package.data_objects import (
    TruckDetectInput,
    TruckDetectOutput,
    TruckDetectResult,
    TruckCarNumInput,
    TruckGuidPosResult,
    TruckGuidResult,
)
from algl_truck_detect_package.utils.debug_util import det_debug_img_save
from algl_truck_detect_package.services.TruckGuidService import TruckGuidService
from algl_truck_detect_package.services.TruckSafetyService import TruckSafetService
from algl_truck_detect_package.services.TruckDetectService import TruckDetectService
from algl_truck_detect_package.services.TruckResultStabService import AlglFieldStabilizer
from algl_truck_detect_package.utils.common_util import is_out_camera_blind_spot
from rtg_algorithm_interfaces.msg import GuidTask
from algorithms_package.configs import config_det_guid, config_det_guid_c22
from algorithms_package.algl_utils.ImageProcess import ImageProcess
from sensor_device_interfaces.msg import PlcMsg
from rtg_common_package.base.process_base import AlglProcessBaseWithConfig, AlglProcessContext, AlglProcessIOHelper


class TruckDetectProcess(AlglProcessBaseWithConfig[TruckDetectInput, TruckDetectOutput, AlglTruckDetectConfig]):
    def __init__(
        self,
        context: AlglProcessContext,
        car_num_process_io_helper: AlglProcessIOHelper[TruckCarNumInput],
        ALGL_CONFIG: AlglTruckDetectConfig,
    ):
        super().__init__(context=context, config=ALGL_CONFIG)

        self.cid: str = self.process_id
        self.image_process: ImageProcess = ImageProcess()
        self.detect_service: TruckDetectService = TruckDetectService(
            self.cid, ALGL_CONFIG, car_num_process_io_helper, self.image_process
        )
        self.guid_service: TruckGuidService = TruckGuidService(self.cid, ALGL_CONFIG)
        self.safety_service: TruckSafetService = TruckSafetService(self.cid, ALGL_CONFIG)

        self.class_colors = ALGL_CONFIG.CLASS_COLOR
        self.detect_polygon = np.array(ALGL_CONFIG.DETECT_AREA[self.cid]).reshape(-1, 2)
        self.truck_polygon = np.array(ALGL_CONFIG.HAS_TRUCK_AREA[self.cid]).reshape(-1, 2)

        self.guid_pos: TruckGuidPosResult | None = None
        self.det_res: TruckDetectResult = TruckDetectResult()
        self.guid_res: TruckGuidResult = TruckGuidResult()
        self.last_blind_spot_state: bool = True

        self.dir_stab = AlglFieldStabilizer()
        self.type_stab = AlglFieldStabilizer()
        self.load_stab = AlglFieldStabilizer()

    def load_model(self) -> None:
        from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector

        if self.process_id == "38":
            self.guid_detector: YOLOv5Detector = YOLOv5Detector.from_config(config_det_guid_c22)
        else:
            self.guid_detector: YOLOv5Detector = YOLOv5Detector.from_config(config_det_guid)
        cv2.setNumThreads(8)
        print(f"{self.process_id} init start truck_detect rec")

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
            
            # result_item.append((klass_id, klass_name, score, (x1, y1, x2, y2), (xo, yo, w, h)))
            # match id:
            #     case "19": obj_lst.append((4, "car_front", 0.9, (2060, 617, 2264, 786), (2162, 752, 204, 169)))
            #     case "20": obj_lst.append((4, "car_front", 0.9, (1550, 635, 1700, 775), (1625, 705, 150, 140)))
            #     case "38": 
            #         obj_lst.append((4, "car_front", 0.9, (3175, 535, 3500, 960), (3337, 747, 325, 425)))
            #         obj_lst.append((1, "car", 0.9, (550, 490, 3500, 1024), (2025, 767, 2950, 534)))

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

            # current_blind_spot_state = is_out_camera_blind_spot(plc_info, id)
            # if current_blind_spot_state and not self.last_blind_spot_state:
            #     self.reset_stabilizer()
            # self.last_blind_spot_state = current_blind_spot_state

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
                if self.config.ALWAYS_SAVE_DEBUG_IMG or self.det_res.has_truck:
                    det_debug_img_save(
                        img,
                        self.detect_polygon,
                        self.truck_polygon,
                        self.guid_pos or TruckGuidPosResult(),
                        self.guid_res,
                        self.class_colors,
                        id,
                        extra_text=f"det_res: \n{self.det_res.to_pretty_str()}\nguid_res: \n{self.guid_res} \ntrolley_pos: {plc_info.trolley_pos:.2f}  \nhoist_height: {plc_info.hoist_height:.2f}",
                    )

    def _make_output(self) -> TruckDetectOutput:
        return TruckDetectOutput(self.det_res, self.guid_res)

    def _renew_result(self) -> None:
        self.det_res = TruckDetectResult()
        self.guid_res = TruckGuidResult()
        self.guid_pos = None

    def reset_stabilizer(self) -> None:
        self.dir_stab.reset()
        self.type_stab.reset()
        self.load_stab.reset()
