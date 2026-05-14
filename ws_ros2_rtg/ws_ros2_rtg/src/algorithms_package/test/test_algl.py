from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_baynum
from algorithms_package.algorithms.lane_seg.deeplab import DeeplabV3
from algorithms_package.algorithms.ppocr.infer_rec import OCR_rec
from algorithms_package.configs import config_det_baynum
from algorithms_package.algorithms.ppocr.paddlev5_cntr_ocr import OCR_Process as paddlev5_cntr_ocr_process
import cv2
import numpy as np

# 测试yolo / ocr相关
def test_yolodet():
    from algorithms_package.configs import config_det_baynum
    baynum_detector = YOLOv5Detector.from_config(config_det_baynum)

    img = cv2.imread("/home/hit_repo/ws_ros2_rtg/src/algorithms_package/test_data/bay_test.jpg")
    res = baynum_detector.infer([img])[0]
    print(res)

    img_crop_list = []
    for class_id, class_name, score, p1p2, oxywh in res:
        if class_id == 0 and score > 0.5:
            x1, y1, x2, y2 = map(int, p1p2)   
            img_crop_list.append(img[y1:y2, x1:x2])

    ocr_config = '/home/hit_repo/ws_ros2_rtg/src/algorithms_package/algorithms_package/configs/baynum_en_PP-OCRv4_rec.yml'
    ocr_rec = OCR_rec(ocr_config)
    ocr_rec.load_checkpoint()

    for crop_img in img_crop_list:
        print(ocr_rec.predict([crop_img]))

def test_ppocrv5():
    det_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/PP-OCRv5_server_det_infer"
    rec_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/PP-OCRv5_server_rec_infer"
    paddlev5_cntr_ocr_processer = paddlev5_cntr_ocr_process(det_model_dir, rec_model_dir)
    img = cv2.imread("/home/dnt/ws_ros2_rtg/src/algorithms_package/test_data/20250911-194940.jpg")
    res = paddlev5_cntr_ocr_processer.process_imgs([img])
    print(res)

# 测试车道线分割
def test_laneseg():
    import os
    from PIL import Image
    from ament_index_python import get_package_share_directory
    model_p = '/home/hit_repo/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/lane_seg.pth'
    # model_p = os.path.join(get_package_share_directory('algorithms_package'), 
    #                             'weights', 'lane_seg.pth')
    
    lane_seg = DeeplabV3(model_path=model_p)

    img = cv2.imread('/home/hit_repo/ws_ros2_rtg/src/algorithms_package/test_data/lane.jpg')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(np.uint8(img))
    mask_ = np.array(lane_seg.detect_image(img))
    mask_ = cv2.cvtColor(mask_, cv2.COLOR_RGB2GRAY)

    cv2.imwrite('/home/hit_repo/ws_ros2_rtg/src/algorithms_package/test_data/lane_res.jpg', mask_)

def test_corner_kpts():
    from algorithms_package.algorithms.yolov8.predictor.kpt_predictor import YOLOv8Pose
    from algorithms_package.algorithms.yolov8.predictor.det_predictor import YOLOv8Det
    from algorithms_package.configs import config_kpt_cntr_corner, config_det_stackland_v8

    corner_kpts_predictor = YOLOv8Pose.from_config(config_kpt_cntr_corner)
    img = cv2.imread("/home/dnt/ws_ros2_rtg/src/algorithms_package/test_data/corner.jpg")

    res = corner_kpts_predictor.infer(img)[0]
    points = res.keypoints.data.cpu().numpy()[0]
    print(points)
    print(points[0][:2], points[3][:2])
    cv2.imwrite('./kpts_res.jpg', res.plot())
    
    corner_det_predictor = YOLOv8Det.from_config(config_det_stackland_v8)
    res = corner_det_predictor.infer(img)[0]
    
    # xywh, conf, cls = res.boxes.xywh.data.cpu().numpy(), \
    #     res.boxes.xywh.data.cpu().numpy(), res.boxes.xywh.data.cpu().numpy(),
    boxes = res.boxes.data.cpu().numpy()
    print(corner_det_predictor._model.names)
    for x1, y1, x2, y2, conf, cls_id in boxes:
        print(x1, y1, x2, y2, conf, cls_id, corner_det_predictor._model.names[cls_id])

    cv2.imwrite('./box_res.jpg', res.plot())
