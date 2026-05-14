builtin_interfaces/Time stamp
FixedFrameId frame_id # 自定义帧ID
int32 device_id
int32[] track_ids  # 追踪ID数组，长度与检测框数量一致，未追踪目标的ID为-1
int32[] class_ids  # 检测到的目标类别ID
string[] class_names  # 检测到的目标类别
float32[] scores     # 对应置信度
# 检测框数组嵌套平铺为一维数组，提升内存存取性能, {{x,y,w,h},{x,y,w,h},{x,y,w,h}}
float32[] bboxes_data
uint32 bboxes_rows
uint32 bboxes_cols
# 关键点数组嵌套平铺为一维数组，提升内存存取性能, {{{x,y,conf},{x,y,conf},{x,y,conf}}, ...}
float32[] keypoints_data
uint32 keypoints_rows  # 对应检测框数量
uint32 keypoints_cols # 每个检测框的关键点数量
uint32 keypoints_channels # 每个关键点包含x,y,conf三项
# 掩码数组嵌套平铺为一维数组，提升内存存取性能，区别于bbox和关键点，掩码大小不固定
int32[] mask_data
uint32 mask_rows              # 对应掩码数量
uint64[] mask_cols_size       # 每个掩码的像素点数量，格式为{size},{size},...
uint32[] mask_cols_wh         # 每个掩码的宽高，格式为{w,h},{w,h},...