# 基于 CUDA 11.8 的 Ubuntu 镜像
# 注意：如果需要在容器内访问宿主机网络上的lidar设备（如pavo2），
# 建议使用host网络模式运行容器：docker run --network=host ...
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y sudo git apt-utils
RUN useradd -ms /bin/bash -G sudo -u 1000 dnt
RUN echo "dnt ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/dnt \
    && chmod 0440 /etc/sudoers.d/dnt

USER dnt

# 安装 ROS2 Humble 及常用依赖
RUN sudo apt-get install -y software-properties-common
RUN sudo add-apt-repository universe
RUN sudo apt-get update
RUN sudo apt-get install -y curl gnupg2 lsb-release locales net-tools iputils-ping
RUN sudo locale-gen zh_CN zh_CN.UTF-8
RUN sudo update-locale LC_ALL=zh_CN.UTF-8 LANG=zh_CN.UTF-8
RUN sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
RUN sudo echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
RUN sudo apt-get update
RUN sudo apt-get upgrade -y
RUN export LANG=zh_CN.UTF-8 && sudo echo "tzdata tzdata/Areas select Asia" | sudo debconf-set-selections && \
    sudo echo "tzdata tzdata/Zones/Asia select Shanghai" | sudo debconf-set-selections && \
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y ros-humble-desktop ros-dev-tools ros-humble-cv-bridge python3-pip

# 安装gstreamer及python绑定 需要在挂载了gpu后装
# RUN sudo apt-get install -y gstreamer1.0-tools gstreamer1.0-plugins-base \
# gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
# gstreamer1.0-plugins-ugly gstreamer1.0-libav \
# python3-gi gir1.2-gst-plugins-base-1.0 gir1.2-gstreamer-1.0

# RUN gst-inspect-1.0 cudaconvert

RUN sudo mv /usr/lib/x86_64-linux-gnu/gio/modules/libgiolibproxy.so /usr/lib/x86_64-linux-gnu/gio/modules/libgiolibproxy.so.bak

# 设置工作目录
WORKDIR /home/dnt/ws_ros2_rtg

# 复制全部工程代码到容器
COPY ./ /home/dnt/ws_ros2_rtg

RUN sudo chmod -R 777 /home/dnt/ws_ros2_rtg

# 复制外部依赖文件
RUN sudo cp -r ./third_party/lib /usr/local
RUN sudo cp -r ./third_party/include /usr/local
RUN sudo cp -r ./third_party/sbin /usr/local

RUN sudo chmod -R 755 /usr/local

RUN sudo ldconfig

# 安装 Python 依赖（如有 requirements.txt）
RUN pip config list
RUN sudo pip install --no-cache-dir -r /home/dnt/ws_ros2_rtg/requirements.txt
RUN sudo pip install --no-cache-dir -r /home/dnt/ws_ros2_rtg/requirements-torch.txt
RUN python3 -m pip install paddlepaddle-gpu==3.1.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/

WORKDIR /home/dnt
RUN git clone https://github.com/Livox-SDK/Livox-SDK.git
WORKDIR /home/dnt/Livox-SDK
RUN git fetch --all

# 设置环境变量
# ENV LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/root/MediaPlayControl_V7.3.7.44_linux64/Libs
# ENV ROS_LOCALHOST_ONLY=1
# ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp
RUN echo '\
export PATH=$HOME/.local/bin:$PATH\n\
source /opt/ros/humble/setup.bash\n\
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp\n\
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/ws_ros2_rtg/zero_copy_fastDDS.xml\n\
export RMW_FASTRTPS_USE_QOS_FROM_XML=1\n\
export ROS_LOCALHOST_ONLY=1\n\
export ROS_DISABLE_LOANED_MESSAGES=0\n\
source $HOME/ws_ros2_rtg/install/setup.bash\n\
export LD_LIBRARY_PATH=/home/dnt/.local/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH\n\
' >> /home/dnt/.bashrc

RUN sudo ldconfig

WORKDIR /home/dnt/ws_ros2_rtg

RUN sudo rosdep init
RUN rosdep update

# 默认启动命令
# ...existing code...
CMD ["/bin/bash", "-c", "source /opt/ros/humble/setup.bash && source /home/dnt/ws_ros2_rtg/install/setup.bash && exec bash"]