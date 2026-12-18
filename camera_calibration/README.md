# D405 标记观察与外参采样

`capture_marker.py` 读取 D405 和可选的机器人测量位姿，不发送机器人运动或夹爪命令。
它保存观察样本，不会把单次观察声明为有效的相机到基座标定。
固定相机标定过程中，相机与基座保持不动，标记相对末端保持刚性固定。
若标记重新夹持、转动或滑动，应开始新的采样会话，不混合前后观测。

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
