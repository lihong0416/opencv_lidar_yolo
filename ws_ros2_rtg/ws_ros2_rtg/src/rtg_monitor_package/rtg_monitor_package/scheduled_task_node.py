#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.timer import Timer
import os
import shutil
import time
from datetime import datetime, timedelta
from loguru import logger
from typing import List, Dict
from .zmq_msg_archiver import ZmqMsgArchiver
from .configs.scheduled_task_config import config as task_config

class ScheduledTaskNode(Node):
    """
    定时任务节点
    功能：
    1. 每天00:00执行 ZmqMsg 数据归档（压缩并删除旧数据）
    2. 每天00:00清理旧图片文件
    """
    
    def __init__(self):
        super().__init__('scheduled_task_node')
        
        # 初始化日志
        self._setup_logging()
        
        # 读取任务配置
        self._load_task_config()
        
        # 初始化 ZmqMsg 归档器
        self._init_archiver()
        

        
        # 创建定时器（每分钟检查一次，确保能在指定时间精确执行）
        self.daily_timer = self.create_timer(
            60.0,  # 每分钟检查一次
            self._daily_cleanup_check
        )
        
        self.get_logger().info("定时任务节点已启动")
        logger.info("定时任务节点已启动")
    
    def _load_task_config(self):
        """从配置文件加载任务配置"""
        # 图片清理配置
        image_config = task_config.IMAGE_CLEANUP_CONFIG
        self.image_retention_days = image_config['retention_days']
        self.image_path = image_config['image_path']
        
        # ZmqMsg 归档配置
        archive_config = task_config.ZMQ_ARCHIVE_CONFIG
        self.zmq_archive_config = {
            'enabled': archive_config['enabled'],
            'backup_dir': archive_config['backup_dir'],
            'retention_days': archive_config['retention_days'],
            'batch_size': archive_config['batch_size'],
            'dry_run': archive_config['dry_run'],
        }
        
        logger.info(f"任务配置已加载: 图片保留={self.image_retention_days}天, 图片路径={self.image_path}")
        logger.info(f"ZmqMsg归档配置: 启用={self.zmq_archive_config['enabled']}, "
                   f"备份目录={self.zmq_archive_config['backup_dir']}, "
                   f"保留天数={self.zmq_archive_config['retention_days']}天, "
                   f"测试模式={self.zmq_archive_config['dry_run']}")
    
    def _init_archiver(self):
        """初始化归档器"""
        if self.zmq_archive_config['enabled']:
            try:
                self.archiver = ZmqMsgArchiver(
                    backup_dir=self.zmq_archive_config['backup_dir'],
                    retention_days=self.zmq_archive_config['retention_days'],
                    batch_size=self.zmq_archive_config['batch_size'],
                    dry_run=self.zmq_archive_config['dry_run'],
                )
                logger.info("ZmqMsg 归档器初始化成功")
            except Exception as e:
                logger.error(f"ZmqMsg 归档器初始化失败: {e}")
                self.archiver = None
        else:
            self.archiver = None
            logger.info("ZmqMsg 归档功能已禁用")
    
    def _setup_logging(self):
        """设置日志系统"""
        log_format = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} - {message}"
        
        # 创建日志目录
        log_dir = "./node_logs/scheduled_task"
        os.makedirs(log_dir, exist_ok=True)
        
        # 添加日志处理器
        logger.add(
            sink=f"{log_dir}/scheduled_task.log",
            format=log_format,
            rotation="1 day",
            retention="30 days",
            level="INFO",
        )
    
    def _daily_cleanup_check(self):
        """每日清理检查（每天00:00执行）"""
        try:
            current_time = datetime.now()
            today = current_time.date()
            
            # 检查是否到达00:00，且今天还未执行过
            if current_time.hour == 0 and current_time.minute == 0:
                logger.info("开始执行每日定时任务（00:00）")
                
                # 执行 ZmqMsg 归档任务
                if self.archiver is not None:
                    self._archive_zmq_msg()
                
                # 执行图片清理任务
                self._cleanup_old_images()
                
                logger.info("每日定时任务执行完成")
                
        except Exception as e:
            logger.error(f"每日清理检查失败: {e}")
    
    def _archive_zmq_msg(self):
        """归档 ZmqMsg 数据"""
        if self.archiver is None:
            logger.error("归档器未初始化，无法执行归档任务")
            return
        
        try:
            logger.info("开始执行 ZmqMsg 归档任务...")
            result = self.archiver.archive_old_data()
            
            if result.get("success"):
                logger.info(
                    f"ZmqMsg 归档完成: 总计 {result.get('total_count')} 条, "
                    f"已归档 {result.get('archived_count')} 条, "
                    f"已删除 {result.get('deleted_count')} 条, "
                    f"文件大小 {result.get('file_size_mb', 0):.2f} MB, "
                    f"备份文件: {result.get('backup_file')}"
                )
                if result.get("file_hash"):
                    logger.info(f"文件校验和: {result.get('file_hash')}")
            else:
                logger.error(f"ZmqMsg 归档失败: {result.get('error')}")
                
        except Exception as e:
            logger.error(f"ZmqMsg 归档任务失败: {e}", exc_info=True)
    
    def _cleanup_old_images(self):
        """清理旧图片文件夹"""
        try:
            image_path = self.image_path
            if not os.path.exists(image_path):
                logger.warning(f"图片路径不存在: {image_path}")
                return
            
            cutoff_date = datetime.now() - timedelta(days=self.image_retention_days)
            deleted_count = 0
            total_size_freed = 0
            
            logger.info(f"开始清理 {self.image_retention_days} 天前的图片文件夹...")
            
            # 遍历日期文件夹
            for date_folder in os.listdir(image_path):
                date_folder_path = os.path.join(image_path, date_folder)
                
                # 检查是否为日期格式文件夹 (YYYY-MM-DD)
                if not os.path.isdir(date_folder_path) or not self._is_valid_date_folder(date_folder):
                    continue
                
                try:
                    # 解析日期
                    folder_date = datetime.strptime(date_folder, '%Y-%m-%d')
                    
                    if folder_date < cutoff_date:
                        # 计算文件夹大小
                        folder_size = self._get_folder_size(date_folder_path)
                        
                        # 删除整个日期文件夹
                        shutil.rmtree(date_folder_path)
                        deleted_count += 1
                        total_size_freed += folder_size
                        
                        logger.info(f"删除旧图片文件夹: {date_folder_path} (大小: {folder_size / (1024*1024):.2f} MB)")
                        
                except Exception as e:
                    logger.error(f"删除文件夹失败 {date_folder_path}: {e}")
            
            logger.info(f"图片文件夹清理完成: 删除 {deleted_count} 个文件夹，释放 {total_size_freed / (1024*1024):.2f} MB")
            
        except Exception as e:
            logger.error(f"清理旧图片文件夹失败: {e}")
    
    def _is_valid_date_folder(self, folder_name: str) -> bool:
        """检查是否为有效的日期文件夹"""
        try:
            datetime.strptime(folder_name, '%Y-%m-%d')
            return True
        except ValueError:
            return False
    
    def _get_folder_size(self, folder_path: str) -> int:
        """获取文件夹大小"""
        total_size = 0
        try:
            for dirpath, dirnames, filenames in os.walk(folder_path):
                for filename in filenames:
                    file_path = os.path.join(dirpath, filename)
                    if os.path.exists(file_path):
                        total_size += os.path.getsize(file_path)
        except Exception as e:
            logger.error(f"计算文件夹大小失败 {folder_path}: {e}")
        return total_size
    


def main(args=None):
    rclpy.init(args=args)
    
    try:
        task_node = ScheduledTaskNode()
        rclpy.spin(task_node)
    except KeyboardInterrupt:
        logger.info("定时任务节点被用户中断")
    except Exception as e:
        logger.error(f"定时任务节点运行失败: {e}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        logger.info("定时任务节点已关闭")


if __name__ == '__main__':
    main()
