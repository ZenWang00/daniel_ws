# VLM 规划的抓管与插杯实验

此入口迁移原 `Planned-Tulip` 插花实验，将花换为黑色管子、瓶子换为杯子。
基线是 `master-thesis-workspace/main@7f1d398d5dffbc2bec3932f290ef6993c5c8617e`。
VLM 根据任务和同帧关键点返回有顺序的 `pick` 或 `pick → insert` 阶段，
并给出管子角色、各杯子的杯口/内底参考点及语义权重。执行端校验计划格式后使用已有控制技能；
启动参数启用规划入口，不直接决定 VLM 必须输出哪个阶段。

流程为：稳定 RGB-D → SAM → Astra 筛选任务 mask → DINO 关键点 →
Astra 生成阶段计划 → GraspNet/FR3 筛选管子抓姿 → 原抓取控制 → 原 RGB-D 插花控制。
只将管子交给 GraspNet，杯子是插入目的地；碰撞点云仍保留周围物体。
两次 VLM 都只在初始化调用，B 重算不会再次调用。

## 在 station 更新和启动

已经建好 `runtime vision grasp` 镜像时，这次只需更新挂载的源码，无需重建镜像或重新部署 M70q：

```bash
cd /home/marcomaccarini/shared/daniel_ws
git pull --ff-only
python3 docker/station.py cups --task "抓取黑色管子并将其插入杯子" --calibration camera_calibration/d405_franka_mount04_4poses_v1.json --api-config franka_stream/.env.cups
```

默认 PREVIEW 不发送机器人目标或夹爪动作。它运行识别、VLM 计划、功能点绑定和抓姿生成，
不会假装完成抓取并进入真实插入。`--insert` 是上述默认任务的简写；
`--task "抓取黑色管子并保持夹持"` 可让 VLM 返回仅 `pick` 的计划。
仍只支持这两个技能，不是任意任务执行器。不加 `--insert` 或 `--task` 时保留旧圆柱体抓取入口。

在 M70q 控制器与 FCI 已正常运行、预览中的角色和候选正确时，执行命令为：

```bash
python3 docker/station.py cups --task "抓取黑色管子并将其插入杯子" --calibration camera_calibration/d405_franka_mount04_4poses_v1.json --api-config franka_stream/.env.cups --live
```

`.env.cups`、API 地址、密钥、模型缓存和本地标定保留。两阶段模型沿用 `gpt-6-astra`。
设备检查可使用同一命令的 `--check`，代替 `--live`；它无需 API，
不验证 VLM 计划、抓取后交接或实际插入。

## 手柄与阶段

- 候选准备后摇杆回中一次，随后直接操作；不要求 LB。
- 保留原抓取的 A 按下沿：末端进入 grasp 的 5 cm 范围后确认，沿已有 pre-grasp 路径接近并闭合。
- 闭合动作结束后，若 VLM 计划有 `insert`，保持当前位置，等待一帧新的有效 RGB-D 与实测末端配对，
  自动进入搬运/插入；不需要第二次 A。再次回中后用同一二维摇杆操作。
- 插入沿用 `RGBDTulipControl`：摇杆与杯子语义先验共同选择目的地，靠近杯口时调整管子姿态，
  持续向内推动时下降；反向输入先垂直退出，再允许换杯。回中停止目标推进。
- **B** 在抓取或插入期间请求重算抓姿：保持当前位姿，用按键之后的有效跟踪帧执行 GraspNet/IK。
  正在执行的夹爪动作须先取消并确认终止。完成后回到抓取阶段，仍需新的初次抓取 A；
  不自动松爪、不重跑 SAM/VLM、不替换物体身份。
- `Q`、`Esc` 或终端 `Ctrl+C` 退出。机器人故障或通信异常仍停止，不自动恢复控制器。

不加入支架识别、脱架阶段、抓空判断或自动释放。动作结束不等于抓住物体，是否抓空由人判断。
首次抓取前原有的张爪准备保留；闭合后、B 重算及插入完成都不自动张爪。

抓取摇杆默认 `--stick-speed 0.01`；插入目标推进默认继承该值，可另设 `--insertion-speed`。
A 确认后的自动平移固定为 0.01 m/s。
这些是目标推进参数，不是机械臂实际速度或关节速度保证。视觉处理较慢时只消费新帧，
不积累等待时间后跳动追赶。Franka 保护和原控制器跟随限制保留。

## 直接使用功能关键点

VLM 从已有编号点选择管身抓取参考、轴向参考，以及每个杯子的杯口中心和内底参考。
每个杯口/内底可以选 **一个或多个点**：单点直接使用，多点取 Franka base 中 XYZ 的算术均值。
不要求完整杯沿、水平圆形、限定杯径、覆盖角、圆拟合精度，也不检查所选杯底是否低于杯口。
没有恰好位于中心或内底的点时，模型选择最合适的现有候选作近似，不需要证明几何正确。
同一杯的两种角色可以共用候选点；不会由模型编造自由坐标或不存在的点 ID。
规划入口使用同一采点方法（每个物体一个整体 mask，DINO 与三维坐标共同聚类），每个 mask 最多 24 个候选、8 mm 合并带宽，
给管端、管身和杯口提供更密的可选点；旧抓取入口参数不变。

不需要填写支架或管子尺寸，也不要求先估计管径。管端可使用最合适的已有点；
未指定端点时使用两个轴向点作插入参考，并在日志中标记近似来源。
轴只需非零，不再限定至少 4 cm。抓取后使用一帧新的有效观测交接，不再等待三帧几何稳定。
数据仍须能用于计算：ID 对应、有限坐标、有效姿态及图像/实测末端的时间配对仍检查。

原控制器允许遮挡期间使用此前观测的持物几何与实测 FK 继续引导，日志明确标为 `manual_fk`，
不把它记作新的视觉测量或抓取验证。缓存仍绑定同一物体和实际观测帧。
插入目标沿用原 22 mm 偏移，但现在相对于模型选定的内底参考；参考到位标记为 `TARGET_REACHED`，
表示估计点之间达到了目标关系，**不表示真实插入或物理间隙已验证**。默认的不确定度仍记录，
不再将 ±8 mm 区间能否完全落入 ±5 mm 认证区间作为这个参考到位的门槛。
完成后保持夹持，由操作者判断实际结果。原速度设置、工作空间、跟随与通信检查和 Franka 保护保持有效。
多关键点保留 mask 内局部匹配，但本入口不再按初始点间距离是否保持刚体一致而否决整组观测。
长时间遮挡或物体离开原局部搜索范围可能需要退出后重新初始化；实物跟踪效果仍待验证。

## 日志和验证范围

每次仍保存到 `tmp/cups/session-*`，新增：

- `insertion_semantic_prompt.json`、`insertion_numbered_keypoints.png`：实际任务与同帧证据。
- `insertion_semantics.json`、`compiled-plan.json`：模型原始阶段、校验后的计划、角色与权重。
- `initial-insertion-geometry.json`、`insertion-handoff-*.json`：参考点、均值方法、近似来源及抓取后交接帧。
- `events.jsonl`：计划接受、阶段转换、B 请求/取消等待和几何不足原因。
- `insertion_control_state` 记录插入控制状态和观测来源变化；原故障诊断保存最近输入、实际状态、目标及失败位置。

本地回归与实机验收分别记录在 [验证记录](../docker/CUPS-VALIDATION.md)。
本次离线测试不能证明实际管子/杯子的识别、标定精度、GPU 延迟、抓取或插入效果。

源码来源：原 `planned_tulip_planner.py` 的阶段计划接口、`PlannedTulipApproach` 的抓取基线，
以及 `planned_tulip_rgbd_run.py` 实际调用的 `tulip_rgbd_control.py`。
真机适配去掉支架/抓取分类，泛化杯子数量，使用实测 EE 与 RGB-D，不修改 M70q 实时轨迹算法。
