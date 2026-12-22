# Franka 黑色圆柱体抓取实验

完整的 **VLM 规划抓管 → 插杯** 使用 `cups --task "抓取黑色管子并将其插入杯子"`，
见 [抓管与插杯说明](Tube-Cups-README.md)。以下记录不带 `--task` 的原抓取入口。

当前任务是“抓取一个黑色圆柱体”。沿用原三杯实验的抓取与控制流程
`master-thesis-workspace@7f1d398d5dffbc2bec3932f290ef6993c5c8617e`：

**稳定 RGB-D → SAM → Astra 按任务筛选 mask → DINO 关键点 → Astra 选择圆柱体关键点 → GraspNet 筛选 → 手柄与实测末端更新意图 → A 确认 → 接近并闭合 → 人工判断抓取结果。**

station 运行相机、视觉、手柄和 ROS 客户端；M70q 继续运行原实时控制器。
目标标记为 `cylinder_01`，只选一个完整物体 mask 和一个最终跟踪点，语义权重为 1。
只有一个目标时 `intent` 始终为 100%，不表示已经到达可抓取位置；A 的距离门控仍然有效。
后段选点不再要求杯口或把手；无匹配目标、多个目标无法区分或缺少可用整物体 mask/点时停止初始化。
入口名 `cups`、`.env.cups`、`tmp/cups` 和 `cup_semantics.json` 保留，兼容现有启动命令和日志工具。
这次目标变更只需 `git pull --ff-only` 后重新启动实验，已有镜像和 M70q 控制器无需重新构建或部署。
模型对实际黑色物体的识别、有效深度和抓取效果需在 station 预览验证。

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
`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`MASK_SELECTION_MODEL`、`CUPS_MODEL`，环境变量优先。
密钥只传入 runtime，不传入两个 GPU worker，也不写入实验日志。

已有 `.env.cups` 保留自己的 key 和 API 地址，只需按需设置以下两项：

```dotenv
MASK_SELECTION_MODEL=gpt-6-astra
CUPS_MODEL=gpt-6-astra
```

未配置模型时使用上述默认值；已有 `MASK_SELECTION_MODEL` 和 `CUPS_MODEL` 配置仍然优先，不会被更新代码覆盖。
如果本地 `.env.cups` 仍写着 Luna，请将 `MASK_SELECTION_MODEL` 改为上述值，
或在启动前执行 `export MASK_SELECTION_MODEL=gpt-6-astra`，无需改动 key 和 API 地址。
本次 Astra 默认配置与抓姿自动重试只修改挂载的 Python 源码和配置模板，已有可用镜像时 `git pull` 后重启即可，
不需要重新 build 或下载模型。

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
为保留无需 API 的设备检查，DINO 在该模式下使用全部 SAM masks；报告中
`task_mask_selection.tested` 和 `semantic_selection.tested` 为 `false`。
只有正常预览才验证 Astra 的 mask 筛选和关键点选择两次调用。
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
不会用未稳定的帧继续识别。

SAM 先对这份冻结的 RGB-D 分割，再将原图和编号 mask 图册交给 Astra。
mask 筛选使用 `reasoning_effort=low`，只选择任务可能涉及的已有 mask 编号，不决定最终目标或语义权重。
每个物体只保留一个整体 mask，不再同时保留它的部件（杯口、把手、侧面）。
若返回的 mask 仍有 90% 以上位于另一个更大的已选 mask 内，采点前按部件去掉并写入日志；
超过 `max_mask_ratio`、本身不采点的大 mask 不会吸收其他物体。DINO 只在最终的整体 mask 内采点，
Astra 再选择黑色圆柱体的整物体 mask、一个外表面关键点和语义权重 1。
杯子、机器人和背景不是本任务的目标；同一圆柱体的部件不能重复算作另一个对象。
聚类与原版 ReKep 一致：3 个 DINO 主成分和基座三维坐标分别按 mask 内范围归一化后拼接，
再做 KMeans；每类取 DINO 主成分最接近类中心的像素。此前只用 DINO 主成分，点不保证在空间上铺开。
采点使用原三杯任务的有效配置：每个 mask 最多 8 个聚类候选，随后用
2.5 cm 带宽的全局 MeanShift 合并。带宽不是严格的点间最小距离，
合并后数量由实际几何分布决定，不保证每个物体固定几个候选。
采点高度下限在聚类之前生效：低于 `--keypoint-min-z` 或没有有效深度的部位不会有候选点。
此前迁移误用了通用配置的 5 个候选/6 cm 带宽，现已修正。
两次 API 调用都只在初始化发生，等待期间预览继续更新；保持场景静止到初始化完成。
mask 筛选请求超时为 90 秒，completion token 预算为 4096；失败、空结果或无效编号会停止初始化并保存诊断，不回退到全图采点。
这两项与后段语义选点一致；实际耗时记录在日志中，不代表必定等到超时时间。

筛选接口 `select_task_masks(task, ...)` 不限定对象类别，其他入口以后可传入笔与杯等任务；
当前 `cups` 入口执行“抓取一个黑色圆柱体”，本次没有新增自动抓笔或插笔动作。
两阶段都使用这个任务文本，语义缓存同时绑定任务、选点规则和输入证据；不能复用旧抓杯决策。

GraspNet 没有输出候选、候选无法匹配目标、全部未通过宽度/工作区/端点 IK 检查，
或找不到满足原间距条件的完整抓姿组时，自动重试。每次失败后至少间隔 1 秒，
等待失败之后采集的新 RGB-D，用原 Cutie/DINO 跟踪器更新同一目标，再生成候选。
若关键点或 mask 深度暂时无效，继续等待有效跟踪结果；不重复 SAM 或两次 Astra 调用。
首次准备和 B 键要求的候选重建都使用这一规则，没有次数上限，可用 `Q`、`Esc` 或 `Ctrl+C` 退出。
仍要求已识别目标有一个符合原规则的抓姿；不会因为重试而更换目标或放宽阈值。
重复推理不能保证一定有解，例如物体位置始终不可达时会继续等待和重试。
设备断开、相机/机器人状态过期、推理服务异常、超时或帧错配仍会停止并报告错误。
`--check` 保持一次性检查，不进入这个重试流程。

画面使用同一份经畸变校正的 D405 RGB-D，显示：

- 原始关键点编号、grasp/pre-grasp 和接近方向。
- `intent`：原共享控制器的意图置信度，不是 GraspNet 质量分数。
- 当前选中目标、阶段、摇杆输入就绪状态和关键点观测年龄；`grasp_complete` 表示闭合动作已结束，实际抓取结果由操作者判断。
- 左下角 `stick +X/+Y`：原实验实际使用的摇杆二维映射，与控制器共用数据。

位置统一用 Franka base 表示；角落两根轴表示摇杆方向，不是直接将摇杆轴命名为 base X/Y。
映射仍为“相机右方向在基座水平面上的投影 + 其垂直方向”。

## 执行抓取

`--live` 在视觉初始化前确认 M70q 的 `cartesian_stream_controller` 为 `active`。
之后异步查询控制器状态（每 0.25 秒一次，确认信息最多有效 1 秒），初始化等待、控制循环、
发布目标和新夹爪动作都检查缓存。控制器停用、服务失联或确认过期时停止并说明原因，
不自动恢复或激活；已有夹爪动作的取消/停止处理仍可执行。
状态广播器继续发布、置信度随摇杆变化、目标发布函数返回，都不能代替控制器激活确认。
PREVIEW 和 `--check` 保持订阅/接口检查行为，不要求运动控制器激活。

完成上述检查并确认画面中的候选后，用相同命令加 `--live`：

```bash
python3 docker/station.py cups --live --calibration camera_calibration/baselines/d405_franka_mount03_5poses_v1/calibration.json --api-config franka_stream/.env.cups
```

候选准备完成后先将左摇杆回中一次，再直接推动左摇杆操作。**本抓取入口不要求 LB，
按下或松开 LB 均不影响手动移动、自动接近或夹爪闭合。** 首次推动摇杆或按下新的 A 时，
若夹爪未张开，先张开并等待反馈，期间保持机械臂位置；仅将摇杆回中不会自动张爪。

手柄目标推进参数默认 **0.01 m/s（1 cm/s）**，原三杯参数为 0.14 m/s。
可在启动命令追加 `--stick-speed 0.03` 提高到 3 cm/s；参数单位为 m/s，接受有限的
`0 < 值 <= 0.14`。例如当前 mount04 标定下的启动：

```bash
python3 docker/station.py cups --live --calibration camera_calibration/d405_franka_mount04_4poses_v1.json --api-config franka_stream/.env.cups
```

此参数仅调整摇杆驱动的目标推进，默认首次满推在 20 ms 内推进水平目标 0.2 mm，
半推对应更小增量。原算法会保留未执行的目标领先量（最多 3 cm），并随接近进度调整高度和姿态，
所以该数值不是实际末端、关节或角速度的硬限制，也不能保证不会触发已有的速度/加速度保护。
A 确认后的自动平移目标固定按 0.01 m/s 推进，转姿态按 0.3 rad/s（`cups/control.py` 的 `CAPTURE_SPEED`
和 `CAPTURE_TURN_SPEED`），每段最后 5 mm 也按该速度走完，不直接跳到终点。
两者都不受 `--stick-speed` 影响。每段超时为该段平移或转动所需时间加 5 s，且不少于 8 s。
速度配置在 B 重新计算后保留，写入 `session.json`、启动事件及 `fault.json` 的
`stick_speed_m_s`、`capture_speed_m_s` 和 `capture_turn_speed_rad_s`。

末端距当前选中 **grasp** 不超过 10 cm 时（`cups/control.py` 的 `CAPTURE_RADIUS_M`，原三杯为 5 cm），按新的 A 键按下沿确认；原状态机依次沿基坐标
X、Y、Z 到 pre-grasp，再调整姿态、接近并闭合夹爪。A 在忙碌时不会提交第二次抓取。

手柄输入重新初始化后需要再次回中，之前一直按住的 A 不会被当成新的确认。
输入重置中止抓取时，若夹爪动作尚在执行，会等待取消终止；不再自动张开。
设备断开、机器人故障、反馈过期、通信超时或动作终止未确认仍会停止。
用 `Q`、`Esc` 或 `Ctrl+C` 退出实验。
闭合动作终止且没有设备/通信错误后显示 `grasp_complete`，意为“动作结束，请人工判断”。
不根据动作的 `success` 标志或夹爪宽度判断抓空，不确认物体身份，也不自动张开、重抓或抬升。
仍读取动作接受/终止/取消反馈，避免将未结束的动作与下一条命令重叠；这不等于自动评判抓取结果。
闭合时一直合到碰到物体（目标宽度 5 mm，不用 GraspNet 给的张开宽度），夹持力 40 N，速度不变
（`cups/control.py` 的 `GRIP_TARGET_WIDTH_M`、`GRIP_FORCE_N`）；不额外发送夹持或张开命令，不能据此保证物体实际被夹牢。

独立手柄测试入口 `xbox_teleop.py` 仍使用其原有的 LB 使能规则，与本抓取入口不同。

### B 键重新计算抓取位姿

候选准备完成后，按手柄 **B**，保持当前位置，等候按键之后采集的有效新 RGB-D：
**原目标的 Cutie/DINO 跟踪 → GraspNet → FR3 可达性筛选 → 更新 grasp/pre-grasp。**
两次 Astra 和 SAM 初始化都不重复，ID、关键点和语义权重保留；不是识别一套新物体。
一次尝试内抓姿固定，编号关键点继续跟踪。若原目标跟踪丢失，则等待有效观测；更换目标需重新初始化实验。

- **B** 只重新计算，不发送张开、闭合或自动接近命令。计算中保持机械臂位置，画面继续更新。
- 计算完成后重新将摇杆回中，再操作摇杆或按新的 **A**；计算期间的 A 不会排队执行。
- 闭合后按 B 不会松爪，之后的摇杆操作也不会触发闭合后的自动张开；物体放置和松爪由操作者另行处理。
- 自动接近、夹爪正在动作或取消尚未确认时，B 会被忽略并打印原因，不排队；结束后再按。
- 长按 B 或手柄重连不会重复触发；PREVIEW 也能用 B 更新候选，仍不发送机器人命令。

首次启动时尚未执行的“首个操作前张爪”行为保留；B 本身不触发该动作。

默认末端工作区为 base 坐标 `[0,-0.7,0.02]` 至 `[0.85,0.7,0.90]` 米。
若实验台区域不同，可通过 `--bounds-min X Y Z --bounds-max X Y Z` 显式配置。
视觉选点与抓姿校验使用同一水平范围和高度上限，但高度下限分开：
选点使用 `--keypoint-min-z`（默认 -0.03 m），末端目标与抓姿仍使用 `--bounds-min` 的 Z（默认 0.02 m）。
当前 mount04 标定下桌面约在 -0.037 m；重新标定后应核对桌面高度，并让该值保持在桌面略上方。
降低采点下限不修正深度：细黑管中段的候选仍可能带有数厘米误差。

## 记录和验证范围

每次运行有独立 `tmp/cups/session-*`，包含相机/标定与模型信息、VLM 可见结果、
每次尝试的固定抓姿、状态事件和两个 worker 的日志。模型保存在既有 cache 下，更新代码时复用。

异常停止时保存 `fault.json`，终端会打印路径，`events.jsonl` 的错误事件引用该文件。
它包含异常类型、停止时刻、发送检查使用的确切机器人快照（若异常携带）、
以及最近 100 个控制周期的输入、测量位姿/关节、目标、阶段、相机帧号和周期间隔。
快照附带同一 ROS 消息中的可选 `dq`、`dq_d`、历史运动故障、命令成功率和源时间戳；
缺失字段为 `null`。普通异常没有确切错误快照时保留 `latest_loop_snapshot`，明确标识来源，
不将事后读取冒充故障瞬间的数据。发布尝试数与 `publish()` 返回数分别计数，
返回成功不证明 M70q 接受或机器人执行了目标。
`gripper_submitted` 同样只表示本地夹爪调用返回，实际接受、取消和完成仍以动作反馈为准。
控制器生命周期错误单独记录为 `controller_error`，不混入机器人的物理故障标志。
阶段切换事件另记当次夹爪命令与反馈（原始 action success、ROS 状态、宽度及观测年龄）；
这些是诊断证据，不是对抓空的判断。宽度是轮询时最近的观测，不保证与动作终止同一时刻。
`replan_requested` / `replan_ignored` 记录 B 的处理；新 `attempt-N.json` 记录
`trigger=B`、按键时间和实际使用的新帧。`session.json` 保存人工判断策略与 B 映射。

历史只在内存中有界保存，机器人清理/夹爪取消处理完成后才写入故障文件；
100 个周期在正常 50 Hz 下约为 2 秒，不能替代 M70q 的完整 1 kHz 关节轨迹。
`time` 为 station 单调时钟，`wall_time` 为 station Unix 时间；比较 M70q 日志前需核实两机时钟。
`Q`、`Esc` 和 `Ctrl+C` 正常退出不生成故障文件；进程被强制杀死或断电也无法保证落盘。
这项诊断不调整运动参数、状态检查阈值或机器人保护，不会自动恢复动作。

`numbered_masks.png` 和 `mask_selection_prompt.json` 保存 mask 筛选模型看到的编号图册及任务证据；
`mask_selection.json` 保存选择结果、实际模型、源帧摘要和调用耗时；
失败诊断另存为 `mask_selection_error.json`。
关键点日志区分三个阶段：

- `raw_keypoints.png`：每个实际采样 mask 的采点结果，尚未 MeanShift 合并；`R` 编号只用于诊断。
- `numbered_keypoints.png`：合并后的全部候选，也是提交给 Astra 的编号图。
- `semantic_prompt.json`、`cup_semantics.json`：Astra 的输入及最终选择；圆柱体只选一个最终跟踪点。

`keypoint_diagnostics.json` 保存合并前后全部候选的像素/基座坐标、来源 mask、
最终编号到原始候选的对应关系、各阶段数量、有效参数及其基线来源、同帧摘要。
`selected_mask_ids` 是 VLM 的选择，`sampled_mask_ids` 是去掉部件后实际采样的 mask，
`dropped_part_masks` 记录被去掉的部件、所属整体 mask 和包含比例；`clustering` 记录聚类方法。
`parameter_source` 只说明默认参数的来源，入口改过的值及其原值见 `parameter_overrides`。
报告的 `schema_version` 为 2；版本 1 的 `counts.selected_masks` 与采样 mask 数相同，两者现在分开记录。
逐 mask 记录总像素、有效深度像素、工作区内像素，以及各坐标轴上下界排除数量；
各轴可能排除同一像素，不能将这些数量相加。`effective_config.bounds_min` 的 Z 是采点下限，
不是末端下限；`session.json` 同时保存 `bounds_min` 与 `keypoint_min_z_m`。
两张候选图和这份报告在 Astra 调用前即保存；后段 API 失败、没有可用候选以及
无需 API 的 `--check` 也能留下采点诊断。`--check` 使用全部 masks，不代表任务筛选结果。
终端打印合并前后数量；`events.jsonl` 记录阶段数量、最终选点编号及各阶段耗时。
筛选只限制关键点候选，原始 RGB-D、标定、完整 mask 几何及 GraspNet 环境碰撞上下文保留。

GraspNet 对同一帧运行四次，分别使用离目标可见表面 3、12、15 cm 以内的点和目标四周 15 cm 方框内的
完整点云（`grasp_selection.py` 的 `GENERATION_RANGES_M`），再合并候选，统一做碰撞检查和 NMS。
碰撞检查始终使用完整点云。细长物体能否被识别取决于周围保留多少桌面，且随场景变化，因此不能只用一个范围。
`inference.json` 的 `generation_runs` 按范围记录点数及各阶段候选数，`input.npz` 的
`generation_masks` 记录每个范围实际使用的点。

每次 GraspNet 请求另存到 `grasp-diagnostics/attempt-0001/`，无可行抓姿重试和 B 重新计算依次生成
`attempt-0002/` 等独立目录，不覆盖前次记录。`--check` 使用 `check-0001/`。
这些编号表示推理次数；顶层 `attempt-1.json` 等只在成功安装一组固定抓姿后生成。
`events.jsonl` 的 `grasp_retry_scheduled` 保存失败原因、源帧、重试间隔及诊断目录。
若建点云时已无有效物体表面，尚未启动 GraspNet，该事件的目录为 `null`。

| 文件 | 内容 |
|---|---|
| `input.json`、`input.npz` | 帧号/时间/摘要、对象 ID、工作区和标定摘要；实际同帧 RGB-D、内外参、物体 mask、关键点、输入点云及各生成范围的点标记 `generation_masks`。 |
| `inference.json`、`inference.npz` | 实际采样点云、网络种子与物体判断、解码抓姿、碰撞筛除、NMS 去重及最终抓姿；各阶段数量和编号对应关系。 |
| `selection.json` | 每个物体在各阶段的匹配数量；候选投影、mask 归属、深度误差和拒绝原因；按关键点距离排序、实际验证顺序、宽度/IK 拒绝原文、间距检查及最终选择。 |
| `grasp_candidates.png` | 最终 GraspNet 种子投影；`G` 编号对应最终抓姿数组行号，灰色表示未匹配目标物体，不是 DINO 关键点编号。 |

物体判断被排除的种子、碰撞剔除的抓姿与 NMS 剔除的抓姿分别记录，不能只用最终候选总数
判断模型是否漏掉目标物体。表面匹配记录保留旧版 `cups` 字段名，正常 PREVIEW/LIVE 的对象 ID 为
`cylinder_01`；无需 API 的 `--check` 使用 `check_mask_<id>`，不做目标识别。
未实际校验的抓姿标为 `not_tested`，不会为了日志额外运行 IK；还保存校验所用的实测关节、
末端和工具变换。深度匹配阈值仍为 2 mm，原宽度、IK、距离排序与执行条件不变。
`--check` 只记录阶段覆盖，不进行这次抓姿选择或端点 IK，`validation_tested=false`。

输入在推理前保存；空结果和普通推理异常保留已完成阶段，`inference.json` 标注完成/失败及错误。
推理失败时没有 `selection.json`，因为尚未收到可供匹配的结果。
候选归属或可达性失败也会保存 `selection.json` 和候选投影图。
原始数组保存为不含 pickle 的 NPZ；不受临时 IPC 文件清理影响。
这些写入在 worker 和准备线程完成，不在实时控制循环中写文件。
失败后保留并上传整个 session 文件夹，包含 `grasp-diagnostics/` 内的 JSON、NPZ 和图像。

抓取位姿沿接近方向少走 2 cm（`cups/kinematics.py` 的 `CLOSE_BACKOFF_M`），补偿真机上观察到的多走；
pre-grasp 不变，因此最后一段前进 5 cm。换手爪、改末端设置或重新标定后需重新核对。
控制核心保留原方程、7 cm pre-grasp 偏移、5 mm/3° 到位容差；A 门控由适配层放宽到 10 cm；
抓取入口的手柄推进参数使用上方说明的低速默认值。
FR3 校验检查实际工具变换、工作空间及两端 IK；它不宣称证明整个机械臂运动路径无碰撞。
每个候选同时检查绕接近方向翻转 180° 的等价抓姿，取第 7 关节离限位更远的一个；不另设关节余量门限。
结果中的 `half_turn`、`joint7_margin_rad`、`other_joint7_margin_rad` 记录采用哪一个及两者余量。
单 D405 版本保留 SAM/DINO/Cutie，缺少原双视角的遮挡恢复能力；丢失的点隐藏，固定候选仍保留。

本地测试与 station 硬件测试分开记录，见 [验证记录](../docker/CUPS-VALIDATION.md)。

## M70q 控制器停用与日志更新

终端为准备阶段显示运行秒数；成功安装候选后输出 `READY`（含本次推理编号和帧号），
进入控制循环和第一次发布目标时分别输出提示。第一次发布返回只表示本地发布调用成功，
不表示机械臂已经执行。故障时 `STOP` 给出初始化/控制循环、阶段、发生位置、目标发布次数，
以及距第一次发布的时间；同样的信息保存于 `fault.json`。

先退出所有 cups/手柄运动客户端，再处理 M70q。`franka.sh start` 会激活当前位置保持控制，
并非只读查询。故障后先保存 M70q 的 `ros2_control_node_*.log`；在 Desk 查看并处理实际错误，
确认 FCI 可用后再重新启动。单纯关闭 Desk 浏览器或拉取 station 代码不会激活已停用的控制器。

若日志出现 `Ruckig error: stopping`，它表示轨迹生成器返回错误并导致控制器停用。
短日志包含 `result`（原始错误码）、`dt_s`（使用的控制步长）、`robot_time_s`、
`fresh` 和 `target_age_s`；尚未收到目标时 `target_age_s=-1`。
`result=-111` 是 Ruckig 同步计算失败，不能直接解释为 Franka 关节保护或网络断开。
控制器每步先用 `Continuous` 计算；只有数值失败时，同一步内改用 `Discrete` 再算一次
（`ruckig_policy.hpp`）。两种方式都保留 `Time` 同步和原 v/a/j 限制，目标不变。
启动日志应出现 `duration_discretization=Continuous, then Discrete on a numerical failure`
及编译时 Ruckig 版本；仍显示 `Discrete` 说明 M70q 还在运行旧版本。
用到第二次计算时，日志会出现 `Ruckig: N steps used Discrete`，这是正常情况。
两次都失败时控制器仍停止，短日志另有 `continuous_result` 和 `used_discrete`；另由非实时日志回调保存 `Ruckig failure input` JSON，
包含完整数值输入、限制、模式、版本和采样时间，用于复现。未证明这能消除所有运动故障。

LIVE 宿主启动器在运行前通过只读 SSH 保存 `m70q-baseline.json`，记录进程与日志文件身份/偏移；
实验失败并完成容器清理后，保存 `m70q-failure.json` 和 `m70q-controller.log`。
使用现有 SSH 密钥或 `franka.sh` 的连接复用，不交互询问密码，不把 SSH 凭据挂入容器。
单次收集最多等待 5 秒；连接失败只记录不可用，不改变实验结果。PREVIEW/`--check` 不收集。
日志可能包含运行前上下文，文件元数据会区分原日志、新日志、替换/截断与身份不明；
终端对原日志只显示本次追加的错误。保留整个 session 以便同时检查客户端和 M70q 证据。

M70q 使用编译后的控制器，station 的 `git pull` 只更新源码，不会更新已安装的 `.so`。
若采用仓库管理的 M70q `franka_stream_ws`，部署控制器更新需要以下步骤：

```bash
cd /home/marcomaccarini/shared/daniel_ws
git pull --ff-only
bash franka_stream/franka.sh stop
bash franka_stream/franka.sh deploy
```

`deploy` 会同步仓库中的 `franka_stream` 包（包含配置）到 M70q 并编译。
编译成功、Desk/FCI 已就绪后，在独立终端执行并保持终端打开：

```bash
bash franka_stream/franka.sh start
```

另一个终端只读查询，确认 `cartesian_stream_controller` 为 `active`：

```bash
python3 docker/station.py client timeout 8 ros2 service call /controller_manager/list_controllers controller_manager_msgs/srv/ListControllers '{}'
```

控制器未激活时，新 `cups --live` 会直接报告原因。重新启动成功不证明原 Ruckig 故障已修复；
若再次出错，应保留带具体错误码的新日志。以上部署不需要重建 station 的 Docker 镜像。
