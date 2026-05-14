# 需要配置参数 （每台机需要修改的）
1、大车定位偏移量  TEST_POSITION_ADD
2、大车定位地图  MAP_PATH or Y1Y2.json
3、相机参数配置 camera_matrix / dist_coeffs
4、车道线检测区域 self.seg_roi

# algl_service_config
name, service_id, device_topic_id
algl_gantry_position_package, 3, [id29, id30, id31, id32, id38, id34, id35]

# input
plc data(topic_id35): MC101 [agss1/agss2] -> gantry_deviation/gantry_angle
    单点激光距离滑触线，可以用来计算大车偏差/航向角
camera_frame: (topic_id29/30/31/32/38)
    C18-C21 -> gantry_deviation/gantry_angle
        车道线分割，可以用来计算大车偏差/航向角
    C22 -> gantry_pos
        贝位号检测，辅助大车定位
rtk_msg -> gantry_pos / gps_position (topic_id34)

**todo**:
    逻辑层面，堆场建图，判断堆场号/贝位号/尺寸

# Output
block | string | 所在堆场号
bay_no | string | 当前贝位
bay_size | int | 贝位尺寸
gantry_pos | float | 大车位置
gps_position | float[] | GPS定位坐标【】
gantry_deviation | int | 大车偏差,单位毫米
gantry_angle | float | 大车偏差角度，rad
gps_state | int | GPS状态 0=未连接 1=正常 2=故障

# relate 
