from abc import ABCMeta, abstractmethod

from ..data_objects.enums.rtg_enum import SpreaderSizeEnum


class RtgServiceBase(metaclass=ABCMeta):
    """
    Base class for RTG services.
    """

    @abstractmethod
    def move_hoist(self, v_max: float, target_hoist):
        pass

    @abstractmethod
    def move_gantry(self, v_max, target_gantry):
        pass

    @abstractmethod
    def move_trolley(self, v_max, target_trolley):
        pass

    @abstractmethod
    def pick_ctrl(self, target_hoist):
        pass

    @abstractmethod
    def ground_ctrl(self, object_height):
        pass

    @abstractmethod
    def stack_ctrl(self, object_height, repeat_limits):
        pass

    @abstractmethod
    def load_ctrl(self, target):
        pass

    @abstractmethod
    def auto_steering_step(self):
        pass

    @abstractmethod
    def adjust_spreader(self, size: SpreaderSizeEnum, asyn: bool):
        pass

    @abstractmethod
    def move_trolley_anti_swing(self, v_max, target):
        pass

    @abstractmethod
    def flipper_left(self, value):
        pass

    @abstractmethod
    def spreader_home(self):
        pass
