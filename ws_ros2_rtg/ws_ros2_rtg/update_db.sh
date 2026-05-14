param1=${1:-default}
cd ~/ws_ros2_rtg/src/rtg_dao_package
alembic revision --autogenerate -m $param1
alembic upgrade head