import cv2
from algl_gantry_collision_detect_package.algl_gantry_collision_detect_node import GantryCollisionDetectNode

def test_c20():
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy import node
    rclpy.init(args=None)
    gantry_collision_detect_node = GantryCollisionDetectNode(area_code=3)
    test_img = cv2.imread("./src/algl_gantry_collision_detect_package/test_data/cam_31_org.jpg")
    
    # infer
    imgs, cam_ids = [test_img], [str(31)]
    obj_lsts = gantry_collision_detect_node.gantry_col_detector.infer(imgs)    
    print(obj_lsts)
    
    # 
    obj_in_area = gantry_collision_detect_node._obj_process(obj_lsts[0], str(31))
    # 在区域内，更新识别结果
    if obj_in_area:
        # self.match_obj_info[cam_id].last_object_distance = copy.deepcopy(self.match_obj_info[cam_id].object_distance)
        # self.old_obj_info[str(cam_id)] = copy.deepcopy(self.obj_info)
        # _, _ = self.image_process._save_yolo_img(obj_lst, img, self.get_name(), cam_id)
        # gantry_collision_detect_node._send_det_msg(cam_id)
        gantry_collision_detect_node.logger.warning(f"camera {20} det obj {obj_lsts[0]}")