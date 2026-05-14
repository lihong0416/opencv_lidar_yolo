import os
from queue import Empty, Queue
import threading

import cv2
from regex import E


class ImageService:
    def __init__(self):
        self.image_queue = Queue(maxsize=10)  # 异步存储图像队列
        self.image_save_thread = None  # 图像保存线程
        self.running = threading.Event()

    def start(self):
        """启动图像保存服务"""
        if self.image_save_thread is None and not self.running.is_set():
            self.running.set()
            self.image_save_thread = threading.Thread(target=self._image_worker)
            self.image_save_thread.start()

    def stop(self):
        """停止图像保存服务"""
        if self.image_save_thread is not None and self.running.is_set():
            self.running.clear()
            self.image_save_thread.join()
            self.image_save_thread = None

    def _image_worker(self):
        """图像保存工作线程"""
        while self.running.is_set():
            try:
                image_data = self.image_queue.get(timeout=0.02)
                # 处理并保存图像
                path, image = image_data
                os.makedirs(os.path.dirname(path), exist_ok=True)
                cv2.imwrite(path, image)
            except Empty:
                continue
            except Exception:
                print("error in image service worker")
                continue

    def save_image(self, path: str, image) -> None:
        """异步保存图像（放入队列等待后台线程处理）"""
        try:
            # 只在队列满时才丢弃旧数据，避免无条件丢失
            if self.image_queue.full():
                try:
                    self.image_queue.get_nowait()
                except Exception:
                    pass
            self.image_queue.put((path, image))
        except Exception as e:
            print(f"error saving image to {path}: {e}")

    def save_image_sync(self, path: str, image) -> bool:
        """同步保存图像（直接写入磁盘，确保保存完成后返回）
        
        Args:
            path: 图片保存路径
            image: 图像数据
            
        Returns:
            bool: 保存是否成功
        """
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            cv2.imwrite(path, image)
            return True
        except Exception as e:
            print(f"error saving image sync to {path}: {e}")
            return False