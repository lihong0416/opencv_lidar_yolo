from typing import TypeVar, Type


T = TypeVar("T")


def make_obj_map(cls: Type[T], keys: list[str] | tuple[str, ...]) -> dict[str, T]:
    return {key: cls() for key in keys}
