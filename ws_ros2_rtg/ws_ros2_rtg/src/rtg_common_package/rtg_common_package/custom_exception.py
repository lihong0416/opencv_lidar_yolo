import time
from typing import Optional
from .data_objects.enums.rtg_enum import RtgMoveStepEnum


class RtgWorkFlowException(Exception):
    """Base class for exceptions in the RTG workflow.
       需要给切换手动处理的任务流程异常
    """
    
    def __init__(self, message, err_code: Optional[str] = None):
        super().__init__(message)
        self.err_code: str | None = err_code
        self.detail: str = message
        self.happen_time: int = int(time.time()*1000)  # 异常发生时间时间戳，单位毫秒


class RtgWorkFlowStop(Exception):
    """Exception to stop the RTG workflow.
       停止当前动作，仍然可以自动作业的
    """
    def __init__(self, message: str, err_code: Optional[str] = None):
        super().__init__(message)

class RtgVisException(Exception):
    def __init__(self, message, err_code: Optional[str] = None):
        super().__init__(message)
        self.err_code: str | None = err_code
        self.detail: str = message
        self.happen_time: int = int(time.time()*1000)  # 异常发生时间时间戳，单位毫秒
    