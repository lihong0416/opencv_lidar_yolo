# 定时任务配置
# Scheduled Task Configuration

# 图片清理配置
IMAGE_CLEANUP_CONFIG = {
    # 图片保留天数
    'retention_days': 30,
    # 图片路径
    'image_path': '/data/rtg_pic',
}

# ZmqMsg 归档任务配置
ZMQ_ARCHIVE_CONFIG = {
    # 是否启用归档功能
    'enabled': True,
    
    # 备份目录（会自动创建）
    'backup_dir': './data_test',
    
    # 数据保留天数（超过此天数的数据会被归档并删除）
    'retention_days': 7,
    
    # 每批处理的数据条数（避免内存占用过大）
    'batch_size': 10000,
    
    # 测试模式（True: 不删除数据库数据，False: 删除数据）
    'dry_run': True,
}

# 配置对象
class ScheduledTaskConfig:
    def __init__(self):
        self.IMAGE_CLEANUP_CONFIG = IMAGE_CLEANUP_CONFIG
        self.ZMQ_ARCHIVE_CONFIG = ZMQ_ARCHIVE_CONFIG

config = ScheduledTaskConfig()

