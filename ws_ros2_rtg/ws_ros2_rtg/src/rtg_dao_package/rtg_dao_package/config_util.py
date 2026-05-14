from attr import dataclass
from dynaconf import Dynaconf, LazySettings
from typing import Callable, List, TypeVar

T = TypeVar("T")


def load_configs(path_list: List[str], settings2conf: Callable[[LazySettings], T]) -> T:
    settings: LazySettings = Dynaconf(settings_files=path_list)
    return settings2conf(settings)


@dataclass
class DbConfig:
    driver: str | None = None
    username: str | None = None
    password: str | None = None
    host: str | None = None
    port: int | None = None
    db: str | None = None
