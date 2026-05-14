#!/usr/bin/env python3
"""
ZmqMsg 归档压缩模块
功能：将超过保留天数的 zmq_msg 数据导出、压缩并删除
"""

import os
import json
import gzip
import hashlib
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from loguru import logger
from sqlalchemy import text
from rtg_dao_package.entity_manager import SessionFactory
from rtg_dao_package.entity import ZmqMsg


class ZmqMsgArchiver:
    """ZmqMsg 归档器"""
    
    def __init__(
        self,
        backup_dir: str = "./data_test",
        retention_days: int = 7,
        batch_size: int = 10000,
        dry_run: bool = True,
    ):
        """
        初始化归档器
        
        Args:
            backup_dir: 备份目录路径
            retention_days: 数据保留天数（超过此天数的数据将被归档）
            batch_size: 每批处理的数据条数
            dry_run: 是否为测试模式（True: 不删除数据库数据，False: 删除数据）
        """
        self.backup_dir = backup_dir
        self.retention_days = retention_days
        self.batch_size = batch_size
        self.dry_run = dry_run
        self.compress_level = 9  # 固定使用最高压缩率
        
        # 确保备份目录存在
        self._ensure_backup_dir()
    
    def _ensure_backup_dir(self):
        """确保备份目录存在"""
        try:
            os.makedirs(self.backup_dir, exist_ok=True)
            logger.info(f"备份目录已创建/确认: {self.backup_dir}")
        except Exception as e:
            logger.error(f"创建备份目录失败 {self.backup_dir}: {e}")
            raise
    
    def archive_old_data(self) -> Dict[str, Any]:
        """
        归档超过保留天数的数据
        
        Returns:
            归档结果统计信息
        """
        try:
            logger.info(f"开始归档 ZmqMsg 数据 (保留天数: {self.retention_days}, 测试模式: {self.dry_run})")
            
            # 计算时间阈值（毫秒时间戳）
            threshold_datetime = datetime.now() - timedelta(days=self.retention_days)
            threshold_timestamp = int(threshold_datetime.timestamp() * 1000)
            
            # 被压缩数据的日期（阈值日期）
            archive_date = threshold_datetime.date()
            archive_date_str = archive_date.strftime("%Y%m%d")
            
            logger.info(f"归档时间阈值: {threshold_datetime} (timestamp: {threshold_timestamp})")
            logger.info(f"被压缩数据的日期: {archive_date_str}")
            
            # 统计需要归档的数据量
            total_count = self._count_old_records(threshold_timestamp)
            if total_count == 0:
                logger.info("没有需要归档的数据")
                return {
                    "success": True,
                    "total_count": 0,
                    "archived_count": 0,
                    "deleted_count": 0,
                    "backup_file": None,
                    "file_size_mb": 0,
                }
            
            logger.info(f"需要归档的数据条数: {total_count}")
            
            # 创建月份目录（使用被压缩数据的月份，YYYYMM格式）
            month_str = archive_date.strftime("%Y%m")
            month_dir = os.path.join(self.backup_dir, month_str)
            os.makedirs(month_dir, exist_ok=True)
            
            # 生成备份文件名（使用被压缩数据的日期）
            backup_filename = f"zmq_msg_{archive_date_str}.jsonl.gz"
            backup_path = os.path.join(month_dir, backup_filename)
            
            # 导出并压缩数据
            archived_count = self._export_and_compress(threshold_timestamp, backup_path)
            
            # 获取文件大小
            file_size = os.path.getsize(backup_path) if os.path.exists(backup_path) else 0
            file_size_mb = file_size / (1024 * 1024)
            
            logger.info(f"数据导出完成: {archived_count} 条, 文件大小: {file_size_mb:.2f} MB")
            
            # 如果不是测试模式，删除数据库中的数据
            deleted_count = 0
            if not self.dry_run:
                deleted_count = self._delete_old_records(threshold_timestamp)
                logger.info(f"数据库清理完成: 删除 {deleted_count} 条记录")
            else:
                logger.warning("测试模式: 未删除数据库中的数据")
            
            # 计算文件校验和
            file_hash = self._calculate_file_hash(backup_path) if os.path.exists(backup_path) else None
            
            result = {
                "success": True,
                "total_count": total_count,
                "archived_count": archived_count,
                "deleted_count": deleted_count,
                "backup_file": backup_path,
                "file_size_mb": file_size_mb,
                "file_hash": file_hash,
                "threshold_timestamp": threshold_timestamp,
                "dry_run": self.dry_run,
            }
            
            logger.info(f"归档任务完成: {result}")
            return result
            
        except Exception as e:
            logger.error(f"归档数据失败: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "total_count": 0,
                "archived_count": 0,
                "deleted_count": 0,
            }
    
    def _count_old_records(self, threshold_timestamp: int) -> int:
        """统计需要归档的记录数"""
        session = SessionFactory()
        try:
            count = session.query(ZmqMsg).filter(
                ZmqMsg.timestamp < threshold_timestamp
            ).count()
            return count
        finally:
            session.close()
    
    def _export_and_compress(self, threshold_timestamp: int, backup_path: str) -> int:
        """
        导出数据并压缩
        
        Args:
            threshold_timestamp: 时间戳阈值
            backup_path: 备份文件路径
            
        Returns:
            导出的记录数
        """
        session = SessionFactory()
        archived_count = 0
        
        try:
            # 打开压缩文件
            with gzip.open(backup_path, 'wt', compresslevel=self.compress_level, encoding='utf-8') as gz_file:
                offset = 0
                
                while True:
                    # 分批查询数据
                    records = session.query(ZmqMsg).filter(
                        ZmqMsg.timestamp < threshold_timestamp
                    ).order_by(ZmqMsg.id).limit(self.batch_size).offset(offset).all()
                    
                    if not records:
                        break
                    
                    # 将记录写入 JSON Lines 格式
                    for record in records:
                        record_dict = {
                            "id": record.id,
                            "msg_uid": record.msg_uid,
                            "msg_name": record.msg_name,
                            "sender": record.sender,
                            "receiver": record.receiver,
                            "timestamp": record.timestamp,
                            "crane_id": record.crane_id,
                            "data": record.data,
                        }
                        gz_file.write(json.dumps(record_dict, ensure_ascii=False) + "\n")
                        archived_count += 1
                    
                    offset += len(records)
                    logger.debug(f"已导出 {archived_count} 条记录...")
                    
                    # 如果这批数据少于 batch_size，说明已经处理完
                    if len(records) < self.batch_size:
                        break
            
            return archived_count
            
        finally:
            session.close()
    
    def _delete_old_records(self, threshold_timestamp: int) -> int:
        """
        删除数据库中的旧记录
        
        Args:
            threshold_timestamp: 时间戳阈值
            
        Returns:
            删除的记录数
        """
        session = SessionFactory()
        try:
            # 分批删除，避免长时间锁定
            total_deleted = 0
            
            while True:
                # 先查询一批要删除的 ID
                records_to_delete = session.query(ZmqMsg.id).filter(
                    ZmqMsg.timestamp < threshold_timestamp
                ).limit(self.batch_size).all()
                
                if not records_to_delete:
                    break
                
                ids_to_delete = [r.id for r in records_to_delete]
                
                # 删除这批记录
                deleted = session.query(ZmqMsg).filter(
                    ZmqMsg.id.in_(ids_to_delete)
                ).delete(synchronize_session=False)
                
                session.commit()
                total_deleted += deleted
                
                logger.debug(f"已删除 {total_deleted} 条记录...")
                
                # 如果删除的数量少于 batch_size，说明已经处理完
                if deleted < self.batch_size:
                    break
            
            return total_deleted
            
        except Exception as e:
            session.rollback()
            logger.error(f"删除数据失败: {e}")
            raise
        finally:
            session.close()
    
    def _calculate_file_hash(self, file_path: str) -> Optional[str]:
        """计算文件的 SHA256 校验和"""
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.error(f"计算文件校验和失败: {e}")
            return None

