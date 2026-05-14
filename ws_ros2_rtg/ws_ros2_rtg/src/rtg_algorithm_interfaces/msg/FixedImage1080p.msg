# 固定最大 2K(1920x1080) BGR8：max = 1920*1080*3 = 6220800
# 完全固定大小 payload：data 是定长数组；用 data_size 表示实际有效字节数

builtin_interfaces/Time stamp
FixedFrameId frame_id

uint32 height
uint32 width
uint32 step

uint8 ENCODING_BGR8=0
uint8 encoding

uint32 data_size            # 实际有效字节数（<=MAX_DATA_SIZE）
uint8[6220800] data

# 常量：便于 C++ 端检查/限制，避免硬编码
uint32 MAX_WIDTH=1920
uint32 MAX_HEIGHT=1080
uint32 MAX_DATA_SIZE=6220800
