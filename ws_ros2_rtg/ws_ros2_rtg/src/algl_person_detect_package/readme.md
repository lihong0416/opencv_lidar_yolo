# algl_service_config
人员检测 AlgorithmServiceConfigDao.get_by_id() 获取配置配置文件
大车区域人员检测 / 吊具区域人员检测
name, service_id, device_topic_id
algl_person_detect_package, 4, [id19, id20, id21, id22, id23, id24, id25, id26, id27, id28, id38]

大车区域 4 [19/20/38/39]/35

吊具/小车区域 11 [12/13/14/15/16/17/18]/35



# input
5=集卡车道：C8，C9，C10, C11，C12，C13
6=箱区：C14，C15，C16，C17
7=电气房外侧：C22

topic_id19/20/21/22/23/24/25/26/27/28/38

# output
std_msgs/Header header
int32 area_code
string camera_id
string[] object_list
bool has_object
bool has_person
float32 object_distance

# 关联消息
area_code |	int	| 区域编号 1=大车前左 2=大车前右 3=大车后左 4=大车后右 （电气房侧面向动力房侧）5=集卡车道 6=箱区 7=电气房外侧
cam_code_list |	string[] |	相机传感器列表
has_object | bool | 是否有物体
has_person | bool | 是否有人
object_distance | float | 距离最近障碍物距离,单位米（用于大车轨道方向）
object_list | ObjectInfo[] | 物体列表
state | int | 区域检测状态 0=关闭 1=正常运行 2=故障


# todo 
VisualizationApi 增加相应节点处理消息回调，用节点状态判断是否正常运行