# 固定最大 4K(3840x2160) BGR8：max = 3840*2160*3 = 24883200
# 完全固定大小 payload：data 是定长数组；用 data_size 表示实际有效字节数

builtin_interfaces/Time stamp
FixedFrameId frame_id

uint32 height
uint32 width
uint32 step

uint8 ENCODING_BGR8=0
uint8 encoding

uint32 data_size            # 实际有效字节数（<=MAX_DATA_SIZE）
uint8[24883200] data

# 常量：便于 C++ 端检查/限制，避免硬编码
uint32 MAX_WIDTH=3840
uint32 MAX_HEIGHT=2160
uint32 MAX_DATA_SIZE=24883200
