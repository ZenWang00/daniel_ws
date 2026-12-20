# Franka 抓杯实验

任务是“抓取杯子”，支持单杯和多杯。沿用原三杯实验
`master-thesis-workspace@7f1d398d5dffbc2bec3932f290ef6993c5c8617e`：

**SAM/DINO 提案 → VLM 逐杯选点和语义权重 → GraspNet 筛选 → 手柄与实测末端更新意图 → A 确认 → 接近并抓取。**

station 运行相机、视觉、手柄和 ROS 客户端；M70q 继续运行原实时控制器。

## 更新与首次准备

在 station 的终端执行：

```bash
cd /home/marcomaccarini/shared/daniel_ws
git pull --ff-only
python3 docker/station.py build runtime vision grasp
python3 docker/station.py setup-cups
cp -n franka_stream/.env.cups.example franka_stream/.env.cups
```

在 `franka_stream/.env.cups` 填写自己的 API key。也可使用宿主环境变量
`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`CUPS_MODEL`，环境变量优先。
密钥只传入 runtime，不传入两个 GPU worker，也不写入实验日志。

下面命令中的标定路径是既有基线的示例；使用 station 上实际保留的文件。
标定文件、模型缓存和 `.env.cups` 都是本地资产，`git pull` 不会提供或覆盖它们。

## 检查设备、模型和接口

M70q 上应已有正常运行的控制器和 Franka gripper driver。检查读取
`/franka_robot_state_broadcaster/robot_state` 中同一时刻的末端位姿、关节和
`F_T_EE`，以及 `/franka_gripper/joint_states`。只有 `pose` CLI 能读到坐标，
并不代表这些完整接口都已就绪。

```bash
python3 docker/station.py cups --check --calibration camera_calibration/baselines/d405_franka_mount03_5poses_v1/calibration.json
```

该命令不发送机械臂或夹爪指令，也不调用 VLM。它实际采集 RGB-D，核对相机与标定，
检查 FR3 模型与当前状态，运行 SAM/DINO 提案、Cutie 跟踪、CUDA 扩展和完整 GraspNet 推理。
检查报告写入终端显示的 `tmp/cups/session-*/checks.json`。画面中需要有带有效深度的物体。
相机序列号、原始内参或标定坐标系不匹配时会停止，不能只改 JSON 内的序列号绕过。

## 查看实时画面

```bash
python3 docker/station.py cups --calibration camera_calibration/baselines/d405_franka_mount03_5poses_v1/calibration.json --api-config franka_stream/.env.cups
```

默认是 **PREVIEW**：读取相机、手柄和机器人状态，生成真实候选，但不发布机器人目标或夹爪动作。
首次生成期间保持场景稳定；窗口会显示准备进度。按 `Q`、`Esc` 或终端 `Ctrl+C` 退出。
使用 `--headless` 可关闭窗口，保留运行和日志。

启动时先等待 D405 预热：至少 30 份不同的同步 RGB-D 帧、至少 2 秒，
并检查最近连续 15 帧的亮度统计与有效深度占比是否稳定。
相机提供逐帧曝光/增益信息时也会检查其变化；不提供时在记录中注明只使用图像和深度统计。
亮度统计的窗口变化上限为 4/255，有效深度占比变化上限为 3 个百分点，
曝光/增益窗口变化上限为中位数的 5%（整数容差至少 1）。这些是时间稳定判据，
不代表亮度一定合适，也不验证标定或深度精度。

等待期间预览继续显示最新画面；稳定后才冻结同一份 RGB-D，供 SAM/DINO、VLM 和后续初始化使用。
终端打印选中的帧号。该次 session 中的 `initial_rgb.png` 是实际识别图，
`initial_rgbd.npz` 保存对应的校正后 RGB、米制光学深度、内参和基座外参，
`initial_frame.json` 保存帧号、采集时间和稳定性/曝光记录。
30 秒仍未稳定会停止初始化，并保存最后一帧的 `camera_unstable_*` 诊断（若收到过图像）；
不会用未稳定的帧继续识别。本次纯 Python 取帧更新只需 `git pull` 后重启实验，无需重建镜像。

画面使用同一份经畸变校正的 D405 RGB-D，显示：

- 原始关键点编号、grasp/pre-grasp 和接近方向。
- `intent`：原共享控制器的意图置信度，不是 GraspNet 质量分数。
- 当前选中目标、阶段、LB 状态和关键点观测年龄。
- 左下角 `stick +X/+Y`：原实验实际使用的摇杆二维映射，与控制器共用数据。

位置统一用 Franka base 表示；角落两根轴表示摇杆方向，不是直接将摇杆轴命名为 base X/Y。
映射仍为“相机右方向在基座水平面上的投影 + 其垂直方向”。

## 执行抓取

完成上述检查并确认画面中的候选后，用相同命令加 `--live`：

```bash
python3 docker/station.py cups --live --calibration camera_calibration/baselines/d405_franka_mount03_5poses_v1/calibration.json --api-config franka_stream/.env.cups
```

候选准备完成后先释放 LB，再按住 LB 操作左摇杆。首次启用时若夹爪未张开，
先张开并等待反馈，期间保持机械臂位置。末端距当前选中 **grasp** 不超过 5 cm 时，
按新的 A 键按下沿确认；继续按住 LB，原状态机依次沿基坐标 X、Y、Z 到 pre-grasp，
再调整姿态、接近并闭合夹爪。A 在忙碌时不会提交第二次抓取。

接近或闭合期间松开 LB 会中止当前抓取；若夹爪动作尚在执行，会先等待该动作取消终止，
再执行后续张开。通信超时或终止未确认会停住，不当作抓空重试。
夹爪报告完成后显示 `held_unverified`，表示夹爪动作完成、目标杯身份未验证；
此时松开 LB 或退出不会自动松手，也不会新增抬升或错误恢复动作。

确认抓空才张爪，等待张爪后的有效新帧，再为同一组杯子重新生成 grasp；
VLM 不重新评分，ID 和语义权重保留。一次尝试内抓姿固定，编号关键点继续跟踪。

默认末端工作区为 base 坐标 `[0,-0.7,0.02]` 至 `[0.85,0.7,0.90]` 米。
若实验台区域不同，可通过 `--bounds-min X Y Z --bounds-max X Y Z` 显式配置；
视觉选点与抓姿校验使用同一工作区。

## 记录和验证范围

每次运行有独立 `tmp/cups/session-*`，包含相机/标定与模型信息、VLM 可见结果、
每次尝试的固定抓姿、状态事件和两个 worker 的日志。模型保存在既有 cache 下，更新代码时复用。

控制核心保持原方程与参数，包括 7 cm pre-grasp 偏移、5 cm A 门控、5 mm/3° 到位容差。
FR3 校验检查实际工具变换、工作空间及两端 IK；它不宣称证明整个机械臂运动路径无碰撞。
单 D405 版本保留 SAM/DINO/Cutie，缺少原双视角的遮挡恢复能力；丢失的点隐藏，固定候选仍保留。

本地测试与 station 硬件测试分开记录，见 [验证记录](../docker/CUPS-VALIDATION.md)。
