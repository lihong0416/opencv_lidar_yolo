# 固定最大 2.5K(2560x1440) BGR8：max = 2560*1440*3 = 11059200
# 完全固定大小 payload：data 是定长数组；用 data_size 表示实际有效字节数

builtin_interfaces/Time stamp
FixedFrameId frame_id

uint32 height
uint32 width
uint32 step

uint8 ENCODING_BGR8=0
uint8 encoding

uint32 data_size            # 实际有效字节数（<=MAX_DATA_SIZE）
uint8[11059200] data

# 常量：便于 C++ 端检查/限制，避免硬编码
uint32 MAX_WIDTH=2560
uint32 MAX_HEIGHT=1440
uint32 MAX_DATA_SIZE=11059200
