from enum import Flag, auto


class SysResourcesEnum(Flag):
    cpu = auto()
    memory = auto()
    io = auto()
    net = auto()
    gpu = auto()
