import time
from rtg_common_package.data_objects.api_msg import ApiMsg, StopRtg
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.loggers.db_logger import Api_msg_recorder, Db_handler, Db_logger

def test_db_logger():
    for i in range(20):  
        try:  
            if i % 5 == 0:  
                raise ValueError(f"Test exception {i}")  
            Db_logger.info(f"Test log message {i}")  
        except Exception as e:  
            Db_logger.error(f"Exception occurred: {e}", extra={"category": "test"}, exc_info=True)  

        time.sleep(0.1) 

    Db_handler.close()

def test_msg_recorder():
    testMsg = ApiMsg(
        msg_uid="1234567890",
        msg_name=ApiMsgNameEnum.MC101,
        sender="MC",
        timestamp=16879546201,
        receiver="CT",
        crane_id="656",
    )

    testMsg.data = [StopRtg(stopMode=1)]
    Api_msg_recorder.emit(testMsg);

    Api_msg_recorder.close()