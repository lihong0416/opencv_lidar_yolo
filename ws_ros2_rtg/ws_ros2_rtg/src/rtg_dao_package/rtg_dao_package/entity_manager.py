from ament_index_python.packages import get_package_share_directory
import os
from functools import wraps
from typing import Generic, Iterable, List, Optional, Type, TypeVar
from dynaconf import LazySettings
from sqlalchemy.engine.base import Engine
from sqlalchemy.orm import with_polymorphic, joinedload, subqueryload
from py_common_package.meta_class import Singleton
from .entity import (
    AlgorithmServiceConfig,
    AlgorithmServiceModelConfig,
    Base,
    CameraConfig,
    DeviceConfig,
    ImuConfig,
    LaserSensorConfig,
    LidarConfig,
    ApiConfig,
    PlcConfig,
    RtkConfig,
    SysLog,
    ZmqMsg,
    ModelConfig,
)
from .config_util import DbConfig, load_configs
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
import os
from py_common_package.utils.object_util import shallow_copy


# region init&connect


def settings2conf(settings: LazySettings) -> DbConfig:
    config = DbConfig()
    config.driver = settings.driver
    config.username = settings.username
    config.password = settings.password
    config.host = settings.host
    config.port = settings.port
    config.db = settings.db
    return config


share_dir = get_package_share_directory("rtg_dao_package")
__conf: DbConfig = load_configs(
    [os.path.join(share_dir, "config", "db_config.yml")],
    settings2conf,
)

db_url = f"{__conf.driver}://{__conf.username}:{__conf.password}@{__conf.host}:{__conf.port}/{__conf.db}"
Db_engine: Engine = create_engine(
    url=db_url, pool_size=10, max_overflow=10, pool_timeout=30, pool_recycle=300  # 每隔5分钟回收连接
)
SessionFactory = sessionmaker(bind=Db_engine)
Base.metadata.create_all(Db_engine)

# endregion

# region wrap


def Transactional():
    """
    装饰器，用于管理事务和 Session 的生命周期。
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            session: Session = SessionFactory()
            try:
                result = func(session, *args, **kwargs)
                session.flush()
                session.commit()  # 提交事务
                return result
            except Exception as e:
                session.rollback()  # 回滚事务
                raise e
            finally:
                session.close()  # 确保 Session 被正确关闭

        return wrapper

    return decorator


# endregion

# region DaoBase
T = TypeVar("T")


class DaoBase(Generic[T], metaclass=Singleton):
    def __init__(self, model: Type[T]):
        self.model = model

    def get_by_id(self, id: int) -> Optional[T]:
        """
        根据主键 ID 获取记录
        :param id: 主键 ID
        :return: 查询到的记录或 None
        """
        with SessionFactory() as session:
            return session.get_one(self.model, id)

    def get_all(self) -> List[T]:
        """
        获取所有记录
        :return: 记录列表
        """
        with SessionFactory() as session:
            return session.query(self.model).all()

    def save_all(self, obj_list: Iterable[T]) -> None:
        with SessionFactory() as session:
            session.bulk_save_objects(obj_list, return_defaults=True)
            session.flush()
            session.commit()

    def save(self, obj: T) -> None:
        """
        更新一条记录
        :param obj: 要更新或插入的对象
        :return: 更新或插入后的对象
        """
        with SessionFactory() as session:
            merged_obj = session.merge(obj)
            session.commit()
            session.refresh(merged_obj)
            shallow_copy(merged_obj, obj)

    def delete(self, obj: T) -> None:
        """
        删除一条记录
        :param obj: 要删除的对象
        """
        with SessionFactory() as session:
            session.delete(obj)
            session.commit()

    def delete_all(self, obj_list: Iterable[T]) -> None:
        with SessionFactory() as session:
            for obj in obj_list:
                session.delete(obj)
            session.commit()

    def filter_all_by(self, **kwargs) -> list[T]:
        """
        根据条件过滤记录
        :param kwargs: 过滤条件
        :return: 符合条件的记录列表
        """
        with SessionFactory() as session:
            return session.query(self.model).filter_by(**kwargs).all()

    def filter_single_by(self, **kwargs) -> T | None:
        with SessionFactory() as session:
            return session.query(self.model).filter_by(**kwargs).first()

    def filter_count(self, **kwargs) -> int:
        with SessionFactory() as session:
            return session.query(self.model).filter_by(**kwargs).count()


# endregion

# region camera


class CameraDao(DaoBase[CameraConfig]):
    def __init__(self):
        super().__init__(CameraConfig)


# endregion

# region lidar


class LidarDao(DaoBase[LidarConfig]):
    def __init__(self):
        super().__init__(LidarConfig)


# endregion

# region laser


class LaserSensorDao(DaoBase[LaserSensorConfig]):
    def __init__(self):
        super().__init__(LaserSensorConfig)


# endregion

# region imu


class ImuDao(DaoBase[ImuConfig]):
    def __init__(self):
        super().__init__(ImuConfig)


# endregion

# region rtk


class RtkDao(DaoBase[RtkConfig]):
    def __init__(self):
        super().__init__(RtkConfig)


# endregion

# region PLC


class PlcDao(DaoBase[PlcConfig]):
    def __init__(self):
        super().__init__(PlcConfig)


# endregion

# region SysLog/ZmqMsg


class SysLogDao(DaoBase[SysLog]):
    def __init__(self):
        super().__init__(SysLog)


class ZmqMsgDao(DaoBase[ZmqMsg]):
    def __init__(self):
        super().__init__(ZmqMsg)


# endregion


# region Rtg


class ApiConfigDao(DaoBase[ApiConfig]):
    def __init__(self):
        super().__init__(ApiConfig)


class AlgorithmServiceConfigDao(DaoBase[AlgorithmServiceConfig]):
    def __init__(self):
        super().__init__(AlgorithmServiceConfig)

    def get_by_id(self, id: int) -> Optional[AlgorithmServiceConfig]:
        DeviceConfigPoly = with_polymorphic(DeviceConfig, "*")
        with SessionFactory() as session:
            return (
                session.query(AlgorithmServiceConfig)
                .options(
                    # 让查出的AlgorithmServiceConfig连带所有DeviceConfig子类字段
                    subqueryload(AlgorithmServiceConfig.device_list.of_type(DeviceConfigPoly)),
                    subqueryload(AlgorithmServiceConfig.algorithm_service_model_config_list).subqueryload(
                        AlgorithmServiceModelConfig.model_config
                    ),
                    subqueryload(AlgorithmServiceConfig.algorithm_service_model_config_list).subqueryload(
                        AlgorithmServiceModelConfig.device_config.of_type(DeviceConfigPoly)
                    ),
                )
                .filter(AlgorithmServiceConfig.id == id)
                .one()
            )


# endregion


# region device_config
class DeviceConfigDao(DaoBase[DeviceConfig]):
    def __init__(self):
        super().__init__(DeviceConfig)


# endregion


# region model_config
class ModelConfigDao(DaoBase[ModelConfig]):
    def __init__(self):
        super().__init__(ModelConfig)

    def get_all_with_devices(self) -> List[T]:
        DeviceConfigPoly = with_polymorphic(DeviceConfig, "*")
        with SessionFactory() as session:
            return (
                session.query(ModelConfig)
                .options(subqueryload(ModelConfig.device_list.of_type(DeviceConfigPoly)))
                .all()
            )


# endregion
