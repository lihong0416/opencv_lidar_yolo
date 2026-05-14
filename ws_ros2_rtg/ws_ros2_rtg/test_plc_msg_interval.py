from typing import List
from rtg_dao_package.entity_manager import ZmqMsg
from rtg_dao_package.entity_manager import SessionFactory

from datetime import datetime, timedelta, timezone

from sqlalchemy import asc

tz = timezone(timedelta(hours=8))
start_dt = datetime(2025, 10, 9, 16, 30, tzinfo=tz)
end_dt = datetime(2025, 10, 9, 17, 30, tzinfo=tz)

start_ms = int(start_dt.timestamp() * 1000)
end_ms = int(end_dt.timestamp() * 1000)

def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=tz)

def query_by_ts_range(start_ts: int, end_ts: int):
    with SessionFactory() as session:
        q = (
            session.query(ZmqMsg)
            .filter(ZmqMsg.timestamp.between(start_ts, end_ts), ZmqMsg.msg_name == "MC001")
            .order_by(asc(ZmqMsg.timestamp))
        )
        return q.all()


msg_list: List[ZmqMsg] = query_by_ts_range(start_ms, end_ms)

print(len(msg_list))

last_msg = None

for msg in msg_list:
    if last_msg is None:
        last_msg = msg
        continue

    interval = msg.timestamp - last_msg.timestamp

    if interval > 40:
        print(f"[{ms_to_dt(last_msg.timestamp)} -> {ms_to_dt(msg.timestamp)}] gap={interval} ms")
    last_msg = msg

