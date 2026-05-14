from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig




from rtg_common_package.base.process_base import AlglProcessContext
from ..processes.truck_id_process import TruckIDProcess as OriginalTruckIDProcess


class TruckIDProcess(OriginalTruckIDProcess):
    def __init__(
        self,
        context: AlglProcessContext,
        ALGL_CONFIG: AlglTruckDetectConfig,
    ):
        super().__init__(context, ALGL_CONFIG)