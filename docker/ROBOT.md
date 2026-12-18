# Daniel 实机使用说明

先按 `docker/README.md` 完成安装；以下命令都在
`/home/marcomaccarini/shared/daniel_ws` 执行。

## D405、Xbox 和 X11

`--devices` 按 sysfs 的 D405 VID/PID（`8086:0b5b`）及可选 `DANIEL_D405_SERIAL` 找到实际 USB 节点，
只映射它和 `DANIEL_XBOX_DEVICE`（默认 `/dev/input/js0`）。设备对应的组 ID 一并传入，
SDK 使用 RSUSB 后端，不依赖原模板的 `/dev/video0–11` 列表。
多台 D405 必须指定序列号。插拔后 USB 编号可能改变，应退出容器并重新启动。
宿主需要已有可用的 RealSense/手柄设备权限；检查不会自动改 udev。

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

## 本地实机流程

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
