from datetime import datetime, timedelta, timezone

tz = timezone(timedelta(hours=8))

def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=tz)


def to_dt(s: float) -> datetime:
    return datetime.fromtimestamp(s, tz=tz)