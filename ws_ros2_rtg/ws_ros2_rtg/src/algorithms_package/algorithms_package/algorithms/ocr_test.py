from ppocr.infer_det_rec import OCR_process
cntr_door_config = {
            "ocr_det_config": "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/configs/door_cntr_num_det_r50_db++_td_tr.yml",
            "ocr_rec_config": "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/configs/door_cntr_num_rec_en_PP-OCRv3.yml"
        }
cntr_door_ocr_rec = OCR_process(cntr_door_config) 
