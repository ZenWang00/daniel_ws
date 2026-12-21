# D405 标记观察与外参采样

`capture_marker.py` 读取 D405 和可选的机器人测量位姿，不发送机器人运动或夹爪命令。
它保存观察样本，不会把单次观察声明为有效的相机到基座标定。
固定相机标定过程中，相机与基座保持不动，标记相对末端保持刚性固定。
若标记重新夹持、转动或滑动，应开始新的采样会话，不混合前后观测。

## station 连续预览与按键标定

在 station 宿主的工作区根目录启动：

```bash
python3 docker/station.py calibrate
```

该入口沿用 `station → M70q → Franka` 的连接方式。D405 接在 station，
图像窗口、检测和求解运行在已有 `runtime` 容器中；宿主通过 SSH 读取 M70q
上的有限时长 `libfranka.read` 程序，将实测状态送入容器。只映射 D405，
不要求 Xbox、GPU 或 ROS 控制器；SSH 密钥留在宿主。此入口不会启动控制器、
移动机械臂、操作夹爪或切换 FCI。

先完成下节的一次性准备，再按以下顺序使用：

1. 固定相机和机器人基座，将带标记的方块刚性固定在末端。默认标记为
   `DICT_6X6_50`、ID `2`、实测黑边 `0.040 m`；黑边尺寸不是方块或白纸的外尺寸。
2. 由操作者开启 FCI，保持机器人 Idle。窗口会显示标记检测、机器人连接、
   稳定性、已记录组数，以及最新标定结果实际使用的组数。
3. 绿色 `READY` 出现后，点击相机窗口使其获得键盘焦点，再按 **空格**。
   程序重新检查并保存最近完整的 20 帧稳定窗口；条件不足时不会预约稍后采样。
   与任一已采姿态同时相差不足 5 mm 和 2° 的姿态不重复计数。
4. 关闭 FCI 后手动调整末端，再重新开启 FCI。相机预览持续，断开期间不能采样。
   程序自动重连，并重新积累图像和机器人稳定历史；不必重启脚本。
5. 从第 4 个不同且有效的姿态起自动尝试求解。应改变位置和多个方向的旋转；
   仅平移、围绕同一轴旋转或重复拍摄可能仍无法求解。窗口会提示需要补采的原因。
6. 按 **Q** 或 **Esc**，等待当前保存和最新一轮计算结束后退出。终端显示结果路径。

机器人静止历史覆盖图像窗口及此前至少 1 秒，要求 Idle、位姿变化不超过
1 mm / 0.2°，接收年龄和间隔不超过 0.2 秒。图像使用下述既有视觉门槛。
FCI 断开、读取器到期或重新连接时，旧配对窗口失效；新的稳定历史完整后才允许采样。
相机设备、内参、标记参数或 `F_T_EE` 改变会停止本会话的新采样。
相机被移动或方块重新夹持、滑动时，即使程序未能检测到，也应退出并开始新会话。

每次启动创建 `tmp/d405-calibration/` 下的独立会话目录。可选择尚不存在的目录，
或覆盖设备和标记参数：

```bash
python3 docker/station.py calibrate --output tmp/d405-calibration/my-session \
  --serial CAMERA_SERIAL --dictionary DICT_6X6_50 --marker-id 2 --marker-size-m 0.040
```

将 `CAMERA_SERIAL` 替换为 RealSense SDK 的相机序列号；只有一台 D405 时应省略
`--serial`，由 SDK 使用映射进容器的设备。USB 描述符序列号与 SDK 相机序列号可能
不同，程序不会自动将前者传给 SDK。多台 D405 时，用 `--usb-serial` 或既有
`DANIEL_D405_SERIAL` 配置选择宿主 USB 节点；`--serial` 仅是可选的 SDK 精确筛选。
地址可用 `--ssh-host`、`--remote-reader`、`--robot-ip` 覆盖；完整参数见
`python3 docker/station.py calibrate --help`。

启动时分别打印 USB 节点／USB 序列号和实际 SDK 序列号。相机启动失败时，会打印
SDK 可见设备列表及请求的 SDK 序列号，并保存 `camera_start_error.json`。
这些信息用于区分错误的设备筛选与 SDK 无法访问设备的情况。

### 一次性准备与更新

station 需要可用的 runtime 镜像、D405 设备权限，以及本机桌面 `DISPLAY` 和
`xauth`。使用已有图形入口；远程 SSH 的显示转发需另行配置。相机物理拔插后
USB 节点可能改变，应退出容器再启动。仅更新本标定的 Python/Compose 源码时，
已有 runtime 镜像可继续使用。

SSH 要能无交互登录 M70q，因为自动重连使用 BatchMode。先在 station 宿主
正常登录一次，核实主机身份；已有密钥时可执行 `ssh-copy-id franka@192.168.50.1`。
暂不使用密钥时，也可在另一个终端先建立密码登录的复用连接，并在标定期间保持它：

```bash
ssh -M -N -o ControlMaster=auto \
  -o 'ControlPath=~/.ssh/franka-stream-%r@%h:%p' \
  franka@192.168.50.1
```

默认远端读取器为 `/tmp/d405-calibration/robot_state_reader`。已有该读取器时无需
重新部署；M70q 重启清理 `/tmp` 后需重新准备。以下命令只复制和编译读取器，
不会连接机器人；使用 M70q 原有 `~/franka_ros2_ws` 的 libfranka 环境。
若该工作区实际位置不同，先将命令内的路径改成现有工作区，不需重建或替换机器人栈。
在 station 工作区根目录执行：

```bash
ssh franka@192.168.50.1 'mkdir -p /tmp/d405-calibration/source'
scp camera_calibration/robot_state_reader.cpp franka@192.168.50.1:/tmp/d405-calibration/source/
scp docker/reader-CMakeLists.txt franka@192.168.50.1:/tmp/d405-calibration/source/CMakeLists.txt
ssh franka@192.168.50.1 'bash -s' <<'REMOTE'
set -e
source /opt/ros/jazzy/setup.bash
source "$HOME/franka_ros2_ws/install/setup.bash"
cmake -S /tmp/d405-calibration/source -B /tmp/d405-calibration/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/d405-calibration/build --parallel 2
cat > /tmp/d405-calibration/robot_state_reader <<'READER'
#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
source "$HOME/franka_ros2_ws/install/setup.bash"
exec /tmp/d405-calibration/build/robot_state_reader "$@"
READER
chmod u+x /tmp/d405-calibration/robot_state_reader
REMOTE
```

M70q 需要已有 C++ 编译器、CMake、该工作区的 libfranka 开发文件，以及 Ubuntu
常用的 `bash`、`timeout`、`flock` 和 `setsid` 命令。CMake 找不到
Franka 时先核实已 source 的工作区。SSH 认证失败、主机身份错误或 reader 缺失是
部署问题；按终端提示修复后重新启动。FCI 临时停用则由程序自动等待和重连。

之后更新 station 源码并启动：

```bash
git pull --ff-only
python3 docker/station.py calibrate
```

### JSON 与诊断结果

本会话的 `calibration.json` 沿用 `d405_franka_mount04_4poses_v1.json` 的完整字段布局，
包括 `T_base_camera`、逆变换、`T_ee_marker`、`F_T_EE`、相机内参、标记信息、
`dataset`、`validation`、`source_hashes` 和 `provenance`。所有 ID、时间、哈希及结果
来自本次会话；历史 mount04 文件不是生成新标定所需的输入。

原图、标注图和全部帧检测结果保留；联合角点拟合仅使用通过视觉门槛的帧，并记录
所用索引。候选求解要求至少 4 个不同姿态且通过既有几何检查。正式求解器仍保持
至少 8 组的原门槛，PARK/HORAUD 比较、矩阵残差和逐姿态留一结果如实保存在报告中。
留一分析不参与全量结果的选择。

输出是参考估计：`valid`、`calibrated`、`calibration_valid`、
`independent_validation_passed`、`physical_accuracy_verified` 均不会仅因数量足够
或拟合完成而变为 `true`。低训练误差不等于独立物理精度验证。
保存与求解在后台进行；只有完整且对应当前样本版本的结果才原子更新 `calibration.json`。
失败时保留样本和错误报告，已有成功结果保持原样，界面显示它实际使用的组数。
会话数据位于 Git 忽略的 `tmp/` 中，`git pull` 不会把它变成公开实验数据。

退出采集后，可以仅用已保存会话离线重算，不打开相机、不建立 SSH 连接，
也不需要图形桌面：

```bash
python3 docker/station.py calibrate --solve-only tmp/d405-calibration/my-session
```

此命令只读取 `session.json` 清单中的已接收样本并核对其哈希，不递归把报告中的
派生输入当作新姿态。它在 `reports/offline_<时间及唯一后缀>/` 保存新报告，成功后
原子更新该会话的 `calibration.json`；失败时保留原结果。不应与同会话的采集同时运行。

## 单次采样（保留入口）

先按 `docker/README.md` 构建环境。以下命令在工作区根目录、已映射相机设备的
`runtime` 容器中执行：

```bash
python camera_calibration/capture_marker.py --help
python camera_calibration/capture_marker.py
```

未提供 `--serial` 时由 SDK 选择设备；连接多台相机时应显式指定实际序列号。
程序在采集记录中保存实际启用设备的序列号。默认同时开启彩色 BGR8 与深度 Z16，
分辨率为 `1280×720 @ 30 Hz`，预热 60 帧、观察 20 帧。
默认标记为 `DICT_6X6_50`、ID `2`、边长 `0.040 m`；请按实际标记配置，
尺寸应测量检测角点之间的边长，不能使用整张白纸的尺寸。
仅相机观察仍会保存结果，但因缺少机器人位姿，返回状态码 `2`。

## 机器人配对位姿

FCI 已开启、机器人处于 **Idle**、本地控制器尚未运行时，可使用容器内的有限时长
只读读取器。请将示例 IP 替换成实际机器人地址：

```bash
python camera_calibration/capture_marker.py \
  --with-robot --robot-source local --robot-frame base --robot-ip 172.16.0.2
```

读取器默认在 `/opt/daniel/bin/robot_state_reader`，只调用 `libfranka.read`。
默认持续 30 秒，最多 120 秒；退出或超时会关闭子进程。
它不启动 holding controller，也不恢复错误或修改机器人设置。

控制器已经运行时，使用 ROS 测量话题，避免再建立直接 FCI 连接：

```bash
python camera_calibration/capture_marker.py --with-robot --robot-source ros --robot-frame base
```

ROS 来源是 `/franka_robot_state_broadcaster/current_pose`，要求测量帧与
`--robot-frame` 完全一致。程序不改名或伪造 TF；应核实目标驱动实际发布的帧。
旧 SSH 模式仍可通过 `--robot-source ssh` 使用，需设置 `--ssh-host`、
`--remote-reader` 和 `--robot-ip`。默认 SSH ControlPath 基于当前用户的主目录，
可用 `--ssh-control-path` 改写；程序不创建或发布机器人控制消息。

## 采样检查与输出

机器人静止窗口至少 1 秒，测量年龄不超过 0.2 秒；窗口内位置变化不超过 1 mm、
旋转变化不超过 0.2°。直接读取时还要求 Idle、时间戳递增且工具变换 `F_T_EE` 不变。
相机硬件时间与 ROS 时间属于不同时间域，程序分别记录，不直接相减。

角点默认使用 `apriltag` refinement；每帧标记最短边需至少 50 px，去畸变像素 RMS
不超过 1 px，至少 80% 帧通过。通过帧间标记位姿变化不超过 2 mm / 1°。
两个正深度候选的 RMS 差小于 0.25 px，且位姿差超过 2 mm 或 2° 时会拒绝该帧。
检测使用 SDK 的实际畸变模型反投影角点，随后在归一化平面求 IPPE 位姿；
不会直接把 inverse-Brown 系数当成 OpenCV 普通畸变系数。

结果默认写入 Git 忽略的 `tmp/d405-calibration/` 下的新会话目录，包含采图、标注图、
样本 JSON、相机内参与时间戳、候选位姿以及机器人测量来源。
`ready_for_hand_eye` 仅表示采样门槛通过；`calibration_valid` 不会因此变成 `true`。
平面歧义筛查、低重投影残差和静止检查都不能单独证明物理标定准确。

至少采集 8 个不同静止姿态后，可运行离线求解：

```bash
python camera_calibration/solve_eye_to_hand.py tmp/d405-calibration/SESSION \
  --robot-frame base --output tmp/d405-calibration/solution.json
```

将 `SESSION` 替换为实际采样目录。求解器检查姿态变化、样本去重、方法间一致性与
留一验证；返回 `0` 表示数值检查通过，`2` 表示拒绝，仍需独立验证物理精度。
求解诊断输出不自动补齐双杯采集所需的相机内参、序列号和标定来源字段。

## 本机标定文件

公开仓库不包含实测标定、相机序列号、采图或机器人实验记录。
可将已有完整标定文件保存在 Git 忽略的 `camera_calibration/baselines/` 或 `tmp/` 中，
在双杯采集时显式使用 `--calibration` 指定，例如：

```bash
python franka_stream/pencil_mugs_capture.py \
  --calibration camera_calibration/baselines/local/calibration.json \
  --robot-source local --robot-ip 172.16.0.2 --output tmp/daniel-capture
```

示例路径需要替换为你自己的文件。文件必须包含采集代码要求的相机标识、内参、
`T_base_camera`、坐标帧、单位及原有验证状态；不能使用测试中的合成变换控制实机。
相机与基座位置改变后应重新标定。迁移时保留原始来源、哈希和未验证状态。
`transform_points.py` 与 `reproduce_experiment_baseline.py` 是离线工具，后者还需要
你自行保留的完整标定记录与样本；这些实验文件不会随公开克隆提供。

## 离线测试

```bash
python -m unittest discover -s camera_calibration -p 'test_*.py' -v
```

测试使用合成数据或模拟读取进程，不打开相机、连接机器人或调用模型 API。
