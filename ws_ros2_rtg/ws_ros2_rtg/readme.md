# HIT-RTG

## 开发环境安装

### 开发系统/环境要求

* Ubuntu 22.04.x
* Python3.10.12
* VsCode/ROS插件

### 外部依赖

* Livox-SDK [Livox-SDK/Livox-SDK: Drivers for receiving LiDAR data and more, support Lidar Mid-40, Mid-70, Tele-15, Horizon, Avia.](https://github.com/Livox-SDK/Livox-SDK)
* PostgreSQL（初始化配置参考PostgreSQL相关教程，需要开放tcp连接，默认只允许本地连接）

  ```bash
  sudo apt install postgresql
  ```

* Gstreamer

  ```bash
  sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
  ```

### 安装流程

1. 安装ROS2-humble环境，安装流程参考官网（建议将source加入环境变量） [Ubuntu (deb packages) — ROS 2 Documentation: Humble documentation](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
2. 拉取Livox-SDK仓库到用户根目录

   ```bash
   cd ~
   git clone https://github.com/Livox-SDK/Livox-SDK.git
   cd Livox-SDK
   git fetch --all
   ```

3. 拉取本仓库

   ```bash
   # 以用户根目录为例
   cd ~
   git clone http://10.0.0.211:3000/xuyang/ws_ros2_rtg.git
   cd ws_ros2_rtg
   git fetch --all
   ```

4. 复制第三方依赖库到指定路径

   ```bash
   cd ~/ws_ros2_rtg
   sudo cp -r third_party/lib /usr/local
   sudo cp -r third_party/sbin /usr/local
   sudo cp -r third_party/include /usr/local
   cp third_party/dist/HCNetSDK_python-1.0.0-py3-none-manylinux1_x86_64.whl ~/HCNetSDK_python-1.0.0-py3-none-manylinux1_x86_64.whl
   ```

5. 修改工作空间路径下的requirements.txt，将HCNetSDK-python对应的文件路径修正
6. 安装Python依赖

   ```bash
   cd ~/ws_ros2_rtg
   pip install --no-cache-dir -r requirements.txt
   ```

7. 编译工程

   ```bash
   cd ~/ws_ros2_rtg
   ./build.sh
   ```

   编译成功后可以将执行工作空间安装的source

   ```bash
   source ~/ws_ros2_rtg/install/setup.bash
   ```

   写到~/.bashrc
   重开Vsc刷新环境变量
8. 更新Vsc的代码分析路径，按ctrl+shift+p打开指令菜单，选择ROS: Update C++ Properties执行，重复操作选择ROS: Update Python Path执行
9. 如果没有现成数据库，进入ws_ros2_rtg/src/rtg_dao_package路径，编辑alembic.ini文件修改sqlalchemy.url路径为实际数据库路径，然后执行如下命令

   ```bash
   cd ~/ws_ros2_rtg/src/rtg_dao_package
   alembic upgrade head
   ```

10. 根据需要修改src/rtg_dao_package/config下的数据库连接配置，内网数据库地址为103

### 代码同步
652提交到跳板机上

跳板机上
$ git push  lab multi_ros_node:multi_ros_node


## 项目变更模板
版本版规则：{1}-{2}-{3}，其中{1}=重大版本更新、{2}=小版本迭代、{3}=功能完善和bug修复
``` markdown
# 项目变更日志

## [版本号] - 日期
### 新增
- 实现XX功能
- 添加XX接口

### 优化
- 重构XX模块逻辑
- 提升XX性能

### 修复
- 修复XX崩溃问题
- 修复XX显示bug

### 移除/弃用
- 移除旧接口XX

---

```
