# VLM 规划的抓管与插杯实验

此入口迁移原 `Planned-Tulip` 插花实验，将花换为黑色管子、瓶子换为杯子。
基线是 `master-thesis-workspace/main@7f1d398d5dffbc2bec3932f290ef6993c5c8617e`。
VLM 根据任务和同帧关键点返回有顺序的 `pick` 或 `pick → insert` 阶段，
并给出管子角色、各杯子的杯口关键点及语义权重。执行端校验计划后使用已有控制技能；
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

默认 PREVIEW 不发送机器人目标或夹爪动作。它验证识别、VLM 计划、管端/杯口几何和抓姿，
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
- 闭合动作结束后，若 VLM 计划有 `insert`，保持当前位置，等待新的稳定 RGB-D 与实测末端配对，
  自动进入搬运/插入；不需要第二次 A。再次回中后用同一二维摇杆操作。
- 插入沿用 `RGBDTulipControl`：摇杆与杯子语义先验共同选择目的地，靠近杯口时调整管子姿态，
  持续向内推动时下降；反向输入先垂直退出，再允许换杯。回中停止目标推进。
- **B** 在抓取或插入期间请求重算抓姿：保持当前位姿，用按键之后的有效跟踪帧执行 GraspNet/IK。
  正在执行的夹爪动作须先取消并确认终止。完成后回到抓取阶段，仍需新的初次抓取 A；
  不自动松爪、不重跑 SAM/VLM、不替换物体身份。
- `Q`、`Esc` 或终端 `Ctrl+C` 退出。机器人故障或通信异常仍停止，不自动恢复控制器。

不加入支架识别、脱架阶段、抓空判断或自动释放。动作结束不等于抓住物体，是否抓空由人判断。
首次抓取前原有的张爪准备保留；闭合后、B 重算及插入完成都不自动张爪。

抓取摇杆默认 `--stick-speed 0.03`；插入目标推进默认继承该值，可另设 `--insertion-speed 0.01`。
这些是目标推进参数，不是机械臂实际速度或关节速度保证。视觉处理较慢时只消费新帧，
不积累等待时间后跳动追赶。Franka 保护和原控制器跟随限制保留。

## 关键点与看不见的信息

VLM 从已有编号点选择管身抓取参考、轴向点、可见物理两端，以及每个杯子的至少三个分散杯口点。
杯底有真实观测点时也选出。D405 深度和标定把这些点转换到 Franka base，
杯口由测量点拟合；不让 VLM 直接猜坐标、长度或隐藏杯底。
规划入口沿用原采点方法，每个保留 mask 最多 24 个候选、8 mm 合并带宽，
给管端、管身和杯口提供更密的可选点；旧抓取入口参数不变。

不需要填写支架或管子尺寸。初始视觉能看到两端时估计管长，物体 mask 的深度用于估计径向范围。
未能观察到必要管端或杯口时显示缺失证据，不用杆身中点替代物理管端。
抓取后至少三个不同的新帧提供稳定几何，图像与实测末端时间差不超过 50 ms，
才建立持物参考。单只 D405 看不到背面时，不能凭单帧保证隐藏尺寸。

原控制器允许遮挡期间使用此前观测的持物几何与实测 FK 继续引导，日志明确标为 `manual_fk`，
不把它记作新的视觉测量或抓取验证。杯底缓存只在杯口位置仍与原观测一致时使用。
从未观测到内底时可对准杯口，但保持在杯口上方；不会使用原仿真固定深度回退盲目下降。
有充分观测时保留原目标：管端距内底 22 mm，最终几何判据容差 ±5 mm。
当前未经实物精度验证的默认单点不确定度为 2 mm，配对间隙采用保守 ±8 mm 区间；
这个区间宽于原 ±5 mm 完成判据，**默认不会自动认证 `PASS`**。
程序可引导至目标附近并保持夹持，但最终插入结果由人判断；不会为了显示成功而缩小误差假设。
不能把目标到位、画面状态或模型判断当作物理接触验证。
多关键点使用局部匹配并检查相对距离，拒绝把多个点塌缩到同一处。
长时间遮挡或物体离开原局部搜索范围可能需要退出后重新初始化；实物跟踪效果仍待验证。

## 日志和验证范围

每次仍保存到 `tmp/cups/session-*`，新增：

- `insertion_semantic_prompt.json`、`insertion_numbered_keypoints.png`：实际任务与同帧证据。
- `insertion_semantics.json`、`compiled-plan.json`：模型原始阶段、校验后的计划、角色与权重。
- `initial-insertion-geometry.json`、`insertion-handoff-*.json`：几何来源及抓取后交接帧。
- `events.jsonl`：计划接受、阶段转换、B 请求/取消等待和几何不足原因。
- `insertion_control_state` 记录插入控制状态和观测来源变化；原故障诊断保存最近输入、实际状态、目标及失败位置。

本地回归与实机验收分别记录在 [验证记录](../docker/CUPS-VALIDATION.md)。
本次离线测试不能证明实际管子/杯子的识别、标定精度、GPU 延迟、抓取或插入效果。

源码来源：原 `planned_tulip_planner.py` 的阶段计划接口、`PlannedTulipApproach` 的抓取基线，
以及 `planned_tulip_rgbd_run.py` 实际调用的 `tulip_rgbd_control.py`。
真机适配去掉支架/抓取分类，泛化杯子数量，使用实测 EE 与 RGB-D，不修改 M70q 实时轨迹算法。
