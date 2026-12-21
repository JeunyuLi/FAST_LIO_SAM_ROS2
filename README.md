# FAST_LIO_SAM

## Introduction

基于 FAST-LIO2 的 ROS 2 代码，增加了基于位置先验和 ICP 的回环检测，以及基于 GTSAM 的位姿图优化。当前适配 **ROS 2 Jazzy（Ubuntu 24.04）**，支持 Livox Mid-360 和 Velodyne。

编译标准为 C++17。Jazzy 的 `rclcpp` 不能再用 C++14 编译。

![FAST-LIO-SAM 运行效果](docs/fast_lio_sam_readme.gif)

## Installation

1. 安装基础依赖。Ubuntu 24.04 不要使用 `ppa:borglab/gtsam-release-4.1`，这个 PPA 没有 noble 源。GTSAM 直接安装 Jazzy 仓库中的包：

    ```bash
    sudo apt update
    sudo apt install -y \
        ros-jazzy-pcl-ros \
        ros-jazzy-pcl-conversions \
        ros-jazzy-tf2-eigen \
        ros-jazzy-cv-bridge \
        ros-jazzy-image-transport \
        ros-jazzy-compressed-image-transport \
        ros-jazzy-gtsam
    ```

2. 安装 Livox SDK2。Mid-360 需要这一步；只用 Velodyne 的 `sensor_msgs/PointCloud2` 可以跳过第 2、3 步。

    ```bash
    cd ~/fast_lio_sam_ros2_ws/src
    git clone https://github.com/Livox-SDK/Livox-SDK2.git
    cd Livox-SDK2 && mkdir build && cd build
    cmake .. && make -j$(nproc)
    sudo make install
    touch ../COLCON_IGNORE
    ```

3. 安装 Livox ROS 2 驱动：

    ```bash
    cd ~/fast_lio_sam_ros2_ws/src
    git clone https://github.com/Ericsii/livox_ros_driver2.git
    ```

4. 下载 FAST_LIO_SAM：

    ```bash
    cd ~/fast_lio_sam_ros2_ws/src
    git clone https://github.com/JeunyuLi/FAST_LIO_SAM_ROS2.git
    ```

5. 在工作空间根目录编译。如果 shell 里激活了 conda，先 `conda deactivate`，让 CMake 使用系统 Python 3.12：

    ```bash
    cd ~/fast_lio_sam_ros2_ws
    source /opt/ros/jazzy/setup.bash
    rosdep install --from-paths src --ignore-src -y
    colcon build --symlink-install
    source install/setup.bash
    ```

播放包含 `livox_ros_driver2/msg/CustomMsg` 的 bag 之前，每个终端都要执行 `source install/setup.bash`。否则 `/livox/lidar` 会因为找不到消息包而被忽略。

## Run

`factor_graph_en` 和 `loop_closure_en` 用来覆盖 yaml。不传这两个参数时，使用配置文件里的值。回环约束只有在位姿图打开时才会进入优化。

Velodyne，`velodyne_16.yaml` 默认打开位姿图和回环：

```bash
source install/setup.bash
ros2 launch fast_lio_sam mapping.launch.py \
    config_file:=velodyne_16.yaml \
    use_sim_time:=true \
    factor_graph_en:=true \
    loop_closure_en:=true
ros2 bag play T3F2-2021-08-02-15-00-12_ros2/ --clock
```

只跑 FAST-LIO2 前端：

```bash
ros2 launch fast_lio_sam mapping.launch.py \
    config_file:=velodyne_16.yaml \
    factor_graph_en:=false \
    loop_closure_en:=false
```

打开位姿图、关闭回环：

```bash
ros2 launch fast_lio_sam mapping.launch.py \
    config_file:=velodyne_16.yaml \
    factor_graph_en:=true \
    loop_closure_en:=false
```

Mid-360。`mid360.yaml` 默认关闭位姿图；雷达消息类型是 `livox_ros_driver2/msg/CustomMsg`：

```bash
source install/setup.bash
ros2 launch fast_lio_sam mapping.launch.py \
    config_file:=mid360.yaml \
    factor_graph_en:=true \
    loop_closure_en:=true
ros2 bag play <mid360_ros2_bag>/
```

## ROS 1 to ROS 2

```bash
pip install rosbags==0.10.10
rosbags-convert --src ros1bag.bag --dst ros2bag/
```

## Acknowledgment

感谢 [FAST_LIO2](https://github.com/hku-mars/FAST_LIO2)、[FAST_LIO2_ROS2](https://github.com/Ericsii/FAST_LIO_ROS2)、[FAST_LIO_SAM](https://github.com/kahowang/FAST_LIO_SAM) 的工作。
