from typing import Optional
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
import numpy as np
from rtg_common_package.base.process_base import AlglProcessBaseWithConfig
from algl_truck_detect_package.utils.debug_util import cn_debug_img_save

from algorithms_package.algl_utils.ImageProcess import ImageProcess

from algl_truck_detect_package.data_objects import TruckAlglResult, TruckCarNumInput, TruckCarNumOutput, ImageInfo

from py_common_package.utils.dict_util import make_obj_map

from rtg_common_package.base.process_base import AlglProcessContext

from algl_truck_detect_package.services.TruckResultStabService import AlglFieldStabilizer


class TruckIDProcess(AlglProcessBaseWithConfig[TruckCarNumInput, TruckCarNumOutput, AlglTruckDetectConfig]):
    def __init__(
        self,
        context: AlglProcessContext,
        ALGL_CONFIG: AlglTruckDetectConfig,
    ):
        super().__init__(context=context, config=ALGL_CONFIG)

        self.dir_stab_dir: dict[str, AlglFieldStabilizer] = make_obj_map(AlglFieldStabilizer, self.config.CAMERA_ID_TUPLE)

        self.image_process: ImageProcess = ImageProcess()

    def _crop_img(self, img_src: np.ndarray, p1p2: tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = p1p2
        h, w = img_src.shape[:2]
        return img_src[max(0, y1 - 10) : min(y2 + 10, h), max(0, x1 - 10) : min(x2 + 10, w)]

    def do_run(
        self, data: TruckCarNumInput, frame: Optional[np.ndarray], context: Optional[dict], id: str
    ) -> Optional[TruckCarNumOutput]:
        if frame is None:
            return None
        src_img = frame
        polygon: np.ndarray = data.polygon

        img = self._crop_img(src_img, data.p1p2)
        result_dict = self.car_ocr_rec_c22.process_car_imgs([img])

        if not result_dict["car_num"]["rec_str"]:
            self.dir_stab_dir[id].reset()
            return None

        if self.config.DEBUG:
            cn_debug_img_save(result_dict, img, id, polygon, src_img)

        res = TruckAlglResult()
        res.state = 1
        res.confident = result_dict["car_num"]["rec_score"]
        res.result = str(result_dict["car_num"]["rec_str"]).upper()

        res, changed = self.dir_stab_dir[id].update_with_changed(res)
        if changed:
            image_p, time_stamp = self.image_process._save_ocr_img(img, result_dict, "truck_ocr_node", id)
            res.image = ImageInfo(image_p, time_stamp)

        return TruckCarNumOutput(res)

    def load_model(self) -> None:
        from algorithms_package.algorithms.ppocr.infer_det_rec import OCR_process

        print(self.config.CAR_OCR_CONFIG_C22)
        self.car_ocr_rec_c22 = OCR_process(self.config.CAR_OCR_CONFIG_C22)  # 车号识别模型
        print("init start car_num rec")
