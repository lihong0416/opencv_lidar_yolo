# 固定最大 1K(1280x720) BGR8：max = 1280*720*3 = 2764800
# 完全固定大小 payload：data 是定长数组；用 data_size 表示实际有效字节数

builtin_interfaces/Time stamp
FixedFrameId frame_id

uint32 height
uint32 width
uint32 step

uint8 ENCODING_BGR8=0
uint8 encoding

uint32 data_size            # 实际有效字节数（<=MAX_DATA_SIZE）
uint8[2764800] data

# 常量：便于 C++ 端检查/限制，避免硬编码
uint32 MAX_WIDTH=1280
uint32 MAX_HEIGHT=720
uint32 MAX_DATA_SIZE=2764800
