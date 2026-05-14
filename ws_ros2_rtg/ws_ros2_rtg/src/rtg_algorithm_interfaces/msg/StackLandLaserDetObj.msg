std_msgs/Header header
int32 device_id
int32 state # 检测状态 0=未知、1=正常、2=遮挡、-1=无效
float32 distance # 检测到的距离
int32 type # 0代表小车方向、1代表大车方向
