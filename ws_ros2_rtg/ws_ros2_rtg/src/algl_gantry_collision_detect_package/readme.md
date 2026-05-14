# 测试用例


# algl_service_config
name, service_id, device_id
algl_gantry_collision_detect_package, 2, [id29, id30, id31, id32, id10, id11, id36, id37]

# 需要配置的参数 （每台机需要修改的）
1、相机参数  camera_matrix / dist_coeffs
2、图像的距离转换参数 self.k
3、传感器id与区域编号对应关系 device to area_code self.cam_2_area
4、检测区域配置 self.detect_area
5、点云坐标转换关系 self.TRANSFORM_MATRICES


# input
# 大车防撞相机 
c21 -> area_code1（左前）config_id_32
c20 -> area_code2（右前）config_id_31
c18 -> area_code3（左后）config_id_29
c19 -> area_code4（右后）config_id_30

# 大车防撞雷达
L21 -> area_code1（左前）config_id_37
L20 -> area_code2（右前）config_id_36
L18 -> area_code3（左后）config_id_10
L19 -> area_code4（右后）config_id_11

# output GantryColDetMsg
std_msgs/Header header
int32 area_code
string camera_id
string[] object_list
bool has_object
bool has_person
float32 object_distance

# 对应消息 VI009
area_code |	int	| 区域编号 1=大车前左 2=大车前右 3=大车后左 4=大车后右 （电气房侧面向动力房侧）5=集卡车道 6=箱区 7=电气房外侧
cam_code_list |	string[] |	相机传感器列表
has_object | bool | 是否有物体
has_person | bool | 是否有人
object_distance | float | 距离最近障碍物距离,单位米（用于大车轨道方向）
object_list | ObjectInfo[] | 物体列表
state | int | 区域检测状态 0=关闭 1=正常运行 2=故障

# todo 
VisualizationApi 增加相应节点处理消息回调，用节点状态判断是否正常运行

# record data
ros2 bag record -o ./ros_bag/2025_07_08_gantry_collision_data \
/livox/lidar_3GGDJ9U00100411 \
/livox/lidar_3GGDJ9S00101101 \
/livox/lidar_3GGDJ9U00100181 \
/livox/lidar_3GGDJA500100521 \
/rtg/camera_topic_29 \
/rtg/camera_topic_30 \
/rtg/camera_topic_31 \
/rtg/camera_topic_32 