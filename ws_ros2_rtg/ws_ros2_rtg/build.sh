find ./ -name "build" -exec rm -rf {} +
find ./ -name "install" -exec rm -rf {} +
rosdep install -i --from-path src --rosdistro humble -y
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
