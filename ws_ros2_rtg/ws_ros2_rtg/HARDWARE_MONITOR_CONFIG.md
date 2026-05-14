# 硬件监控配置说明

## 概述

网页监控节点已更新，新增了硬件状态监控功能，监控间隔改为60秒。

## 新增功能

### 1. 传感器IP连通性检查
- 检查所有配置的传感器IP是否能够ping通
- 记录ping时间和连通状态
- 统计在线/离线传感器数量

### 2. GPU状态监控
- 检查GPU数量和型号
- 监控显存使用情况（总显存、已用显存、剩余显存）
- 监控GPU负载和温度
- 设置显存剩余阈值告警

### 3. 磁盘空间监控
- 检查所有磁盘分区空间使用情况
- 特别监控数据盘（/data）和系统盘（/）空间
- 设置磁盘剩余空间阈值告警

### 4. 内存状态监控
- 监控系统内存使用情况
- 设置内存剩余空间阈值告警

## 配置参数

### 传感器IP列表
在 `web_monitor_panel.py` 中配置：

```python
self.sensor_ips = [
    # 相机IP列表
    '192.168.1.100',  # C1
    '192.168.1.101',  # C2
    # ... 更多相机IP
    '192.168.1.120',  # C21
    # 激光雷达IP列表
    '192.168.1.200',  # L1
    '192.168.1.201',  # L2
    # ... 更多雷达IP
]
```

### 硬件监控阈值
```python
self.hardware_thresholds = {
    'gpu_memory_min_gb': 2.0,    # GPU显存最小剩余（GB）
    'system_memory_min_gb': 4.0,  # 系统内存最小剩余（GB）
    'data_disk_min_gb': 10.0,     # 数据盘最小剩余（GB）
    'system_disk_min_gb': 5.0,    # 系统盘最小剩余（GB）
    'ping_timeout': 3.0           # ping超时时间（秒）
}
```

## API接口

### 获取硬件状态
```
GET /api/hardware_stats
```

返回数据结构：
```json
{
    "timestamp": 1234567890.123,
    "sensor_connectivity": {
        "total_sensors": 35,
        "online_sensors": 30,
        "offline_sensors": 5,
        "sensor_details": [
            {
                "ip": "192.168.1.100",
                "status": "online",
                "ping_time_ms": 1.2,
                "last_check": 1234567890.123
            }
        ]
    },
    "gpu_status": {
        "gpu_count": 1,
        "gpus": [
            {
                "id": 0,
                "name": "NVIDIA GeForce RTX 4090",
                "load_percent": 45.2,
                "memory_total_mb": 24576,
                "memory_used_mb": 10240,
                "memory_free_mb": 14336,
                "memory_usage_percent": 41.7,
                "temperature": 65
            }
        ],
        "total_memory_gb": 24.0,
        "used_memory_gb": 10.0,
        "free_memory_gb": 14.0,
        "memory_usage_percent": 41.7,
        "status": "normal"
    },
    "disk_status": {
        "partitions": [
            {
                "device": "/dev/sda1",
                "mountpoint": "/",
                "filesystem": "ext4",
                "total_gb": 500.0,
                "used_gb": 200.0,
                "free_gb": 300.0,
                "usage_percent": 40.0
            }
        ],
        "data_disk_status": "normal",
        "system_disk_status": "normal",
        "overall_status": "normal"
    },
    "memory_status": {
        "total_gb": 32.0,
        "used_gb": 16.0,
        "free_gb": 16.0,
        "available_gb": 20.0,
        "usage_percent": 50.0,
        "status": "normal"
    },
    "overall_status": "normal"
}
```

## 状态说明

### 状态级别
- `normal`: 正常状态
- `warning`: 警告状态（超过阈值但未达到临界值）
- `critical`: 严重状态（所有传感器离线或严重资源不足）
- `error`: 错误状态（监控功能本身出错）

### 阈值设置建议

#### GPU显存
- 最小剩余：2GB（可根据实际使用情况调整）
- 建议：根据AI模型大小和并发数量设置

#### 系统内存
- 最小剩余：4GB（可根据实际使用情况调整）
- 建议：保持系统稳定运行的最小内存

#### 磁盘空间
- 数据盘最小剩余：10GB（存储图像和日志）
- 系统盘最小剩余：5GB（系统运行）

## 使用方法

### 1. 启动监控节点
```bash
ros2 run rtg_monitor_package web_monitor_panel
```

### 2. 访问Web界面
```
http://localhost:8080
```

### 3. 查看硬件状态
在Web界面中查看硬件监控面板，或直接访问API：
```bash
curl http://localhost:8080/api/hardware_stats
```

### 4. 测试硬件监控功能
```bash
python3 test_hardware_monitor.py
```

## 注意事项

1. **IP配置**: 需要根据实际网络环境配置正确的传感器IP地址
2. **阈值调整**: 根据实际硬件配置和使用情况调整监控阈值
3. **网络权限**: 确保系统有ping网络设备的权限
4. **GPU驱动**: 确保安装了正确的GPU驱动和GPUtil库
5. **监控频率**: 60秒的监控间隔可以根据需要调整

## 故障排除

### 常见问题

1. **GPU监控失败**
   - 检查GPU驱动是否正确安装
   - 确认GPUtil库已安装：`pip install GPUtil`

2. **传感器ping失败**
   - 检查网络连接
   - 确认IP地址配置正确
   - 检查防火墙设置

3. **磁盘监控异常**
   - 检查磁盘挂载点
   - 确认有读取磁盘信息的权限

4. **内存监控异常**
   - 检查psutil库是否正确安装
   - 确认系统权限足够
