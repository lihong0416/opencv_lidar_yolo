std_msgs/Header header
string block
string bay_no
int32 bay_size
float32 gantry_pos
float64[] gps_position
int32 gantry_deviation
float32 gantry_angle
int32 gps_state
bool bay_on_position
int32 vision_pos_state # 视觉定位状态: 0=未检测, 1=可用, 2=不可用
float32 vision_offset # 距离贝位中心距离，左- / 右＋
float32 vision_deviation1 # 对照agss1
float32 vision_deviation2 # 对照agss2
bool in_auto_alignment_range
int32 on_position_distance_1
int32 on_position_distance_2
int32 gantry_left_deviation
int32 gantry_right_deviation
int32 trust_state 
bool auto_steering_permit
float32 offset_from_bay_center #相对贝位中心的偏差，正负与大车坐标系保持一致,单位m