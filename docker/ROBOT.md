# Daniel 实机使用说明

先按 `docker/README.md` 完成安装；以下命令都在
`/home/marcomaccarini/shared/daniel_ws` 执行。

## station 连接原来的 M70q

正常迁移路径是 `station → M70q 控制电脑 → Franka 控制箱 → FR3`。
station 替换之前的个人电脑，M70q 上已能工作的控制环境继续使用。
仓库原来的默认参数是：

| 设备或参数 | 值 |
| --- | --- |
| M70q 的 SSH 目标 | `franka@192.168.50.1` |
| station 专用网卡地址 | `192.168.50.2/24`，沿用原客户端地址时确保原电脑已移出这条链路 |
| 控制箱地址，供 M70q 使用 | `172.16.0.2` |
| ROS domain | `77` |

下面是当前 station 的 Type-C 网卡 `enx6c1ff771faf0` 的配置示例。
其他机器先用 `nmcli device status` 核对接口名；这不是通用网卡名称。
创建命令只执行一次，配置名已存在时先查看该配置。

```bash
sudo nmcli connection add type ethernet ifname enx6c1ff771faf0 con-name daniel-franka-client ipv4.method manual ipv4.addresses 192.168.50.2/24 ipv4.never-default yes ipv4.dad-timeout 2000 ipv6.method disabled connection.autoconnect no
sudo nmcli --wait 15 connection up daniel-franka-client
ip route get 192.168.50.1
ping -I enx6c1ff771faf0 -c 3 -W 2 192.168.50.1
ssh -o ConnectTimeout=5 franka@192.168.50.1 'hostname'
```

路由应显示 `dev enx6c1ff771faf0 src 192.168.50.2`。`never-default`
让此配置只服务机器人网段；地址冲突检测失败时，先处理冲突再继续。
如果此前在同一网卡启用了 `daniel-franka-direct`（`172.16.0.1/24`），
启用上面的 client 配置会切换该网卡的活动连接，无需删除其他网络配置。

上述检查只确认网络与 SSH。普通 SSH 登录密码使用 M70q 原来那个账号的密码；
旧电脑上的 SSH 密钥不会随源码仓库自动迁移。

Docker 客户端检查：

```bash
python3 docker/station.py doctor --mode client
python3 docker/station.py client
```

`doctor --mode client` 检查本机 Docker 和到 M70q 的直连路由，不要求 station
运行 PREEMPT_RT，也不替代 SSH 或真实 ROS 通信测试。`client` 在现有 runtime
镜像中设置 Fast DDS 网卡并执行给定命令；省略命令时进入 shell。
它不自动启动 M70q 的控制器。客户端与 M70q 应使用相同 ROS domain 和兼容的
`franka_msgs`；当前镜像消息来自原仓库记录的 `franka_ros2 v3.5.3`。

可以先检查容器的 ROS 初始化和日志写入，这一步不需要 M70q 上的控制器运行：

```bash
python3 docker/station.py run runtime python -c "import rclpy; rclpy.init(); n=rclpy.create_node('daniel_ros_check'); n.get_logger().info('ROS_INIT_OK'); n.destroy_node(); rclpy.shutdown()"
```

应输出 `ROS_INIT_OK`。运行时的 `ROS_HOME` 和 `ROS_LOG_DIR` 使用已挂载的可写缓存，
默认日志保存在 station 的 `tmp/daniel-station/cache/ros/log/`。旧镜像中
`/home/daniel/.ros` 的权限不会影响这个路径；拉取 Compose 更新后重新运行容器即可。

M70q 上的控制器已由操作者启动时，可以接收已有位姿，不发送运动目标：

```bash
python3 docker/station.py client python franka_stream/franka_client.py pose
```

### Desk 与原来的控制流程

SSH/浏览器管理在 station 宿主机执行。安装所需的主机 SSH 客户端和浏览器后，
可以沿用原来的 Desk 入口：

```bash
bash franka_stream/franka.sh desk
```

这会通过 M70q 建立浏览器代理，打开控制箱的 Desk。网络检查阶段只查看状态。
Desk 页面与 M70q 上的 ROS 控制器是两个独立环节：打开网页不会启动控制器，
FCI 已激活也不表示 ROS 位姿话题已经开始发布。
`bash franka_stream/franka.sh start` 是原仓库的显式控制启动命令：它在 M70q
启动驱动、夹爪与 holding controller，不能用作连通性检查。已有控制环境正常时，
迁移客户端不需要重新运行 `deploy`。

双杯实验使用本轮 `controllers.yaml` 和 `load_gripper=false` 的会话启动方式。
原仓库通用 `start` 不会自动加载该会话参数，不应直接替代双杯实验的启动流程。
M70q 已按对应会话启动后，station 上涉及 ROS 的程序改用 `client`，例如：

```bash
python3 docker/station.py client --devices python franka_stream/pencil_mugs_capture.py --robot-source ros --robot-frame base --calibration camera_calibration/baselines/local/calibration.json --output tmp/daniel-capture-01
```

此处标定文件须替换为适用于当前安装关系的实际文件；输出目录应是新目录。
视觉、角色准备等不连接 ROS 的阶段仍使用 `run vision` 或 `run runtime`。

## D405、Xbox 和 X11

`--devices` 按 sysfs 的 D405 VID/PID（`8086:0b5b`）及可选 `DANIEL_D405_SERIAL` 找到实际 USB 节点，
只映射它和 `DANIEL_XBOX_DEVICE`（默认 `auto`）。自动选择具有项目所需摇杆轴和 LB 的唯一手柄，
跳过键盘的 Consumer Control 接口；存在多个符合条件的手柄时需指定宿主设备路径。
手柄在容器内统一映射为 `/dev/input/js0`，与宿主上的编号无关。设备对应的组 ID 一并传入，
SDK 使用 RSUSB 后端，不依赖原模板的 `/dev/video0–11` 列表。
多台 D405 必须指定序列号。插拔后 USB 编号可能改变，应退出容器并重新启动。
宿主需要已有可用的 RealSense/手柄设备权限；检查不会自动改 udev。

### Docker 内的相机和手柄验收

两者均插在 station。以下检查不连接 ROS，也不向机器人发送运动或夹爪命令；
相机检查期间先退出其他正在采集 D405 的程序。

```bash
python3 docker/station.py run --devices runtime python docker/verify_camera.py
```

它按项目的 `1280×720 / 30 Hz` 模式读取 30 组彩色和深度帧，检查帧编号更新，
成功时打印 `D405_STREAM_OK`。在 station 的 `tmp/daniel-station/camera-check/`
打开 `color.png` 和 `depth-preview.png` 查看画面；`depth.png` 保留原始 uint16 深度，
`report.json` 记录深度比例与转换尺度。重复检查会覆盖该目录内这四个检查文件。
`nonzero_depth_percent` 是最后一帧有深度值的像素比例；如果为零，说明帧流已到达，
还需检查物体距离和场景，不能据此认定深度测量正常。此检查不验证标定精度。

先列出 station 上的设备及名称，`MATCH` 表示具备所需摇杆轴和 LB，`SKIP` 表示不符合：

```bash
python3 docker/station.py gamepads
```

旧版 `docker/.env` 可能仍固定为 `/dev/input/js0`，它有时是键盘接口。
将这一项改为 `DANIEL_XBOX_DEVICE=auto`，或用下面命令临时覆盖；更新源码后无需重建镜像。
手柄使用已有的输入预览模式，命令不加 `--live`：

```bash
DANIEL_XBOX_DEVICE=auto python3 docker/station.py run --devices runtime python franka_stream/xbox_teleop.py
```

应看到设备名称和 `PREVIEW: USB input only`。左摇杆上下对应 `X`、左右对应 `Y`，
右摇杆上下对应 `Z`，按下/松开 LB 时 `LB=1/0` 切换。回中后 X/Y/Z 应在死区内归零，
用 `Ctrl+C` 退出。这验证项目使用的三个轴和 LB，未覆盖其余按键/扳机。
若有多个 `MATCH`，将命令中的 `auto` 换成目标手柄的宿主路径，例如 `/dev/input/js1`；
不需要为容器内的 `xbox_teleop.py` 另加设备参数。插拔手柄后重新启动容器以刷新映射。

```bash
# 只读手柄预览，不连接机器人。
python3 docker/station.py run --devices runtime \
  python franka_stream/two_vase_franka.py --output tmp/daniel-input-01 --duration 10

# 可选本地 X11；会为当前显示创建最小 Xauthority 文件，不使用 xhost +。
python3 docker/station.py run --devices --gui runtime
```

`--devices` 对应当前双杯流程，要求 D405 和 Xbox 都已连接。
`--gui` 使用 station 的 X11 会话，需要主机已有 `xauth`；远程 SSH 的显示转发需另行配置。
Intel 集显可以继续承担桌面，视觉服务仅使用指定 NVIDIA GPU。

## 连续相机标定

在 station 桌面终端执行：

```bash
python3 docker/station.py calibrate
```

此入口沿用 `station → M70q → Franka`，自动启用 runtime 的相机窗口，
仅映射 D405，不要求 Xbox。宿主通过 SSH 监督只读状态读取器，容器接收带连接代次
和接收时间的状态流；不向容器挂载 SSH 密钥，也不启动 ROS 控制器。
一次性 SSH／读取器准备、参数、输出格式见
[交互式标定说明](../camera_calibration/README.md#station-连续预览与按键标定)。

将标记方块固定在末端。FCI 开启并回到 Idle 后，等待画面绿色 `READY`，
点击窗口并按空格保存一组。关闭 FCI 手动调整末端时保持程序运行；重新开启后
自动重连并重新等待稳定。第 4 个有效且不同的姿态起自动求解，按 Q/Esc 等待
当前工作结束并退出。本会话的 `calibration.json` 保存在终端显示的新目录，
格式与 mount04 四姿态参考文件一致，验证状态仍据实保留。

首次现场验收请检查以下行为；离线测试不能代替这些硬件检查：

- 不接 Xbox 也能打开 D405 窗口；机器人未连接时仍有相机预览且不能采样。
- 标记过小、遮挡或末端仍在移动时按空格不保存；稳定后保存一组，再按空格不重复计数。
- 多次关闭／开启 FCI 后，无需重启窗口；旧机器人状态不会使画面立即恢复可采样。
- 采集至少 4 个不同角度后，显示实际结果组数和误差；Q/Esc 退出后确认 JSON、
  样本及报告已保存，标定容器和读取进程均退出。

## 可选方案：station 替代 M70q 直接运行 FCI

下面只适用于另行选择的直连部署：`station → Franka 控制箱`，由 station
承担实时控制。仅替换原客户端电脑时，无需执行这一节的 `control` 检查或启动命令。

所有输出目录应使用新的路径。固定相机与机器人基座的相对位置一旦改变，
原标定不能代表新安装关系；用于实机的标定需完成独立精度验证。

1. **Idle 时采样。** Franka FCI 已由操作者开启、机器人处于 Idle，控制器未运行时，
   本地有限时长读取器被动读取测量位姿。它不启动 holding controller、不恢复错误或移动机器人。

下方 `--robot-ip 172.16.0.2` 是示例，请替换成已核实的机器人 IP，
与 `docker/.env` 中的 `ROBOT_IP` 保持一致；这条采样命令的参数不会自动读取该文件。
示例中的 `--calibration` 同样需要换成 station 上保留的有效标定文件；公开仓库不分发实测标定。

```bash
python3 docker/station.py run --devices runtime \
  python franka_stream/pencil_mugs_capture.py \
  --robot-source local --robot-ip 172.16.0.2 \
  --calibration camera_calibration/baselines/local/calibration.json \
  --output tmp/daniel-capture-01
```

控制器已经运行时，采样应改用 `--robot-source ros --robot-frame base`，
避免另开直接 FCI 连接。标定入口同样支持
`camera_calibration/capture_marker.py --with-robot --robot-source local --robot-frame base`。

2. **视觉与角色准备。** 仍需为当前采图生成匹配的 `object_prompts.json`；
   Docker 不会凭空补足目前流程需要的物体提示。明确使用 `--device cuda`。

```bash
python3 docker/station.py run vision \
  python franka_stream/pencil_mugs_keypoints.py \
  --capture tmp/daniel-capture-01 \
  --prompts tmp/daniel-capture-01/object_prompts.json \
  --output tmp/daniel-keypoints-01 --device cuda
```

按 `franka_stream/.env.pencil-mugs.example` 创建本地 API 配置。
密钥保留在本地忽略文件中，不能复制到 Dockerfile 或 build args。
继续生成本轮场景；下面的 `--send` 会提交一次带图像的 API 请求：

```bash
python3 docker/station.py run vision \
  python franka_stream/pencil_mugs_api.py \
  --keypoints tmp/daniel-keypoints-01 --config franka_stream/.env.pencil-mugs \
  --output tmp/daniel-roles-01 --send

python3 docker/station.py run runtime \
  python franka_stream/prepare_two_vase.py \
  --keypoints tmp/daniel-keypoints-01 --roles tmp/daniel-roles-01 \
  --output tmp/daniel-scene-01
```

若角色检查未通过，先处理该轮观测问题。完整参数和数据来源要求见
[双杯实验说明](../franka_stream/Pencil-Mugs-README.md)。

3. **显式启动控制器。** 先核实固件兼容性并在 `.env` 记录
   `DANIEL_ROBOT_SYSTEM_VERSION`，配置经核实的实时 CPU 集，运行控制检查。
   版本字段只是记录，不会替代兼容矩阵核对。

```bash
python3 docker/station.py doctor --mode control --json
# 下面开始连接实机，仅在现场准备和检查完成后执行。
python3 docker/station.py control \
  --controllers-yaml tmp/daniel-scene-01/controllers.yaml
```

入口还会在容器内部实际检查 FIFO 优先级和内存锁定，再运行既有会话 launch。
保留 `load_gripper=false`，不自动 recover、回初始姿态或开夹爪。
另一终端中显式启动当前场景的共享控制：

```bash
python3 docker/station.py run --devices runtime \
  python franka_stream/two_vase_franka.py --live \
  --scene tmp/daniel-scene-01/scene.json --output tmp/daniel-live-01 --duration 0
```

普通 `build`、`config` 和启动 shell 不会自动启动机器人；也没有自动重启控制服务。
