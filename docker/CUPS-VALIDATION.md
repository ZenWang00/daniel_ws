# 抓杯迁移验证记录

日期：2026-12-18。算法基线：`master-thesis-workspace@7f1d398d5dffbc2bec3932f290ef6993c5c8617e`。

## 2026-12-20：修复旧版 Ruckig 测试接口导致的部署失败

M70q 编译新增测试时，`validate_input<false>` 被拒绝，因为其头文件提供非模板成员函数。
在真实 Ruckig 0.9.2 重现了相同编译错误；这确认接口匹配，不推断 M70q 的精确安装版本。
改用新旧接口共同支持的 `validate_input(input, true, true)`，保留有效输入检查和全部测试。
本次只修改测试调用与验证文档，不改变生产轨迹代码或禁用部署测试。

修复后的时序测试在 0.9.2、0.12.2、0.15.3、0.17.3、0.19.4 实库下严格编译并运行通过，
使用 Release `-DNDEBUG -Wall -Wextra -Werror`；0.9.2 的故障快照与 20,000 次并发邮箱测试也通过。
前次四版本测试没有覆盖旧接口，这是前次部署验证的遗漏。仍未在 M70q 实际编译或操作机器人。

## 2026-12-20：Ruckig 同步计算数值失败与中断时点

用户提供的 `session-w_ipnewc` 对应 M70q 日志：控制器于
`1797791820.832245158` 激活，于 `1797791895.513287385` 返回
`result=-111 dt_s=0.001 fresh=1 target_age_s=0.0154277347`，随后被停用。
两条同机日志相差 74.681 秒。`-111` 是 Ruckig 的 `ErrorSynchronizationCalculation`；
这次目标新鲜、采用位置模式。后面的 2.717 ms 超周期出现在错误之后，
不能据此认定超周期是原因。这份记录没有本次 Franka 关节保护错误，
也缺少 Ruckig 失败时的完整输入，不能与此前关节速度不连续的事件混为一谈。

使用上游 [issue #160](https://github.com/pantor/ruckig/issues/160) 的接近停止数值输入，
扩展为 6 轴并使用仓库的线性/角度速度、加速度、jerk 限制，
在真实 Ruckig 0.12.2、0.15.3、0.17.3、0.19.4 均复现有效输入返回 `-111`。
完成时间的连续同步在约 1e-10 秒的尺度失败；按控制周期离散化后该用例通过。
这证明一个可复现的数值失败机制，并不证明现场缺失的输入必然与它相同。

控制器采用 Ruckig 官方 `DurationDiscretization::Discrete`：非零轨迹完成时间
对齐当前控制步长的整数倍，仍使用 `Synchronization::Time`，保留原 v/a/j 限制。
没有放宽 Franka 保护、取消轴间同步、吞掉错误或自动恢复控制器。
这会改变插值完成时序；不改变上层意图、目标、A 确认及抓取状态机。
M70q 必须重新编译部署，station 镜像无需重建。

终端与 `fault.json` 增加运行时长、候选成功轮次、进入控制循环、第一次发布、阶段切换，
以及失败时的位置、阶段、发布次数和距第一次发布的时间。
“发布返回”仍不等于机器人接收或执行。两机墙钟不假设已同步。

LIVE 宿主启动前保存 M70q 日志身份、偏移、进程身份及可用的 Ruckig 包/构建目录信息；
实验失败、所有容器完成清理后再收集有界日志。保存为 `m70q-baseline.json`、
`m70q-failure.json`、`m70q-controller.log`，区分旧上下文、追加内容、文件替换/丢失和截断。
只读 SSH 复用已有连接或密钥，禁止密码交互，5 秒超时；收集不可用不覆盖原始退出结果。
PREVIEW/`--check` 不建立 SSH 连接。测试中均使用临时日志与 SSH 替身，没有访问机器人。

失败输入在实时线程中只作固定大小、无锁邮箱拷贝；非实时定时回调以 17 位精度写 JSON。
记录输入位姿/速度/加速度、目标、限值、时间模式及编译时版本；原错误仍导致停止。
邮箱并发、快照独立性和非有限数值表示通过测试。

### 本地验证

Python 共 **338 项通过**：runtime/控制/手柄回归 **262 passed, 9 skipped**，
跳过的视觉测试在独立环境 **9 passed**，Docker/宿主启动器 **67 passed**。
原核心回归、抓空重试、输入和保护门控继续通过。
时序策略原生 C++ 回归在上述四个真实 Ruckig 版本、Release `-DNDEBUG` 下通过，
包含同步失败对照、无效参数继续报错与停止状态。
邮箱测试在 0.12.2 通过 20,000 次并发证据传输；生产 `update()` 原文与 ROS 接口替身、
真实 Eigen/Ruckig 0.12.2 严格编译并通过静止、运动、超时和错误快照检查。
独立复现命令和版本固定值见 [原生回归说明](../franka_stream/franka_stream/test/README.md)。

离线数值验证覆盖连续/离散/最短周期三种时序配置共 48 组、576 万次更新，
包含静止、固定目标、连续与随机目标、超时制动、步长抖动；检查有限性及各轴 v/a/j。
这些是笛卡尔数值回归，不是 FR3 内部 IK、关节动力学、完整 ROS 插件或实机运动验收。
station/M70q 的实际运动是否持续正常仍需部署后验证。

## 2026-12-20：控制器停用检查与 Ruckig 错误码

用户的 `session-p2abfi8b` 在第六次推理后记录 `candidates_ready` 和 `approach`，
当时 station 仍为 `2550914`。随后只读服务查询显示运动控制器 `inactive`、两个广播器 `active`。
M70q 日志记录控制器激活约 61.48 秒后 `Ruckig error: stopping`，controller_manager 因
`update resulted in an error` 将其停用；约 15.6 ms 的超周期记录出现在此后。
这能解释当前不执行目标，但不能据此认定超周期是原因，或认定此前关节速度故障复发。
没有假设 station 和 M70q 的墙钟已经同步。

抓杯真机入口复用已有 `ControllerStatus`，启动时要求明确的 active 确认；
初始化等待、控制循环、发布目标与新夹爪动作都检查异步缓存。
每 0.25 秒查询一次，确认信息超过 1 秒、控制器停用/缺失或服务不可用时停止。
不自动激活、错误恢复或继续执行；取消、停止、动作结果处理保持可用。
PREVIEW / `--check` 保持订阅和接口检查，不新增控制器激活要求。
`ControllerStatusError` 和 `fault.json.controller_error` 区分控制器生命周期与物理机器人故障；
只有显式传入的机器人样本才随异常保存，不以事后读取冒充故障样本。

M70q C++ 控制器原来的单条错误日志增加 Ruckig 数字返回码、实际使用的控制步长、
机器人时间和目标时效；没有目标时 age 为 -1。轨迹输入、限制、正常更新和错误后停止行为保留。
该源码更新需要 M70q 编译部署；station `git pull` 不会替换 M70q 已安装的控制器库。
部署与恢复步骤见 [抓杯说明](../franka_stream/Cups-README.md#m70q-控制器停用与日志更新)。

### 本地验证

共 **318 项独立测试通过**：SDK/Pinocchio 环境 **309 passed, 9 skipped**（34.18 秒），
上述 9 项视觉测试在 Torch/sklearn 环境 **9 passed**（1.99 秒）。
包含健康机器人状态下的 inactive/失联/过期拒绝、启动失败清理、预览不创建服务客户端、
active 时正常发布、控制器停用后仍能取消夹爪、初始化等待与意图更新前停止、
确切异常样本和错误分类。完整抓空重试、低速配置与原核心回归通过。

当前 C++ `update()` 原文以真实 Eigen 和 Ruckig 0.12.2、GCC 13 严格警告/格式检查编译；
通过 10,000 次静止更新、平移/旋转目标、目标超时制动，以及两种目标时效下的错误日志分支。
另有 16 组、每组 120,000 次的离线数值模拟（含步长抖动）未复现 Ruckig 错误。
这些是带 ROS 接口替身的代码片段检查，不是完整插件构建；M70q 实际库版本和故障输入仍未知。
未进行实际机器人运动或 station GPU 验收，也不声称 Ruckig 根因已经修复。

## 2026-12-20：降低抓杯手柄推进速度

按用户要求，将抓杯适配层默认摇杆目标推进参数从 0.14 降到 **0.03 m/s**，
增加宿主和 runtime 共用的启动选项 `--stick-speed MPS`。例如 `--stick-speed 0.01`
表示 1 cm/s 的目标推进参数；只接受有限的 `0 < MPS <= 0.14`，无效值在启动设备和容器前拒绝。
实际值传入原 `CupPairControl.approach_speed`，抓空重试重建控制核心时继续保留，
并记录于启动提示、`session.json`、启动事件和 `fault.json`。

原三杯核心源码/方程保持不变，较小的指令位移自然参与原意图更新计算。
A 确认后的 `capture_speed=0.04`、路径、容差、无 LB 输入策略和机器人保护保持不变。
默认 50 Hz、首次满推的水平目标增量由 2.8 mm 降为 0.6 mm。
原目标领先量最多 3 cm，高度及姿态仍随进度调整；此参数不是实际末端、关节或角速度上限，
降低它不能保证消除本次速度/加速度保护停止。

### 本地验证

共 **297 项独立测试通过**：SDK/Pinocchio 环境 **288 passed, 9 skipped**（33.98 秒），
上述 9 项视觉测试在 Torch/sklearn 环境 **9 passed**（1.95 秒）。
覆盖默认/自定义/半推/斜向输入的位移、较低速度下原公式与置信度的一致性、回中与反向、
抓空重试后的参数保持、A 接近路径与手柄参数独立、宿主传参和启动前拒绝非法值，
以及完整 runner 的自定义速度/重试/日志。原核心哈希及原版数值回归继续通过。
`git diff --check` 通过，未进行实际机器人运动、相机或 station GPU 验收。

station 更新并重启实验即可，现有镜像无需重建。

## 2026-12-20：运动停止状态与目标历史

用户提供的 `session-82a5xp4k` 在第二次候选选择时状态年龄约 0.227 ms、模式 2、
故障列表为空；候选就绪约 14.3 秒后报错，最后记录阶段为 `approach`。
配套 M70q 日志报告 `joint_velocity_violation` 和
`cartesian_motion_generator_joint_velocity_discontinuity`，随后停用硬件和运动控制器。
日志中约 3.9 ms 的超周期出现在故障/停用之后，不能据此确定它触发了本次故障。
原记录缺少停止前的目标和关节速度，无法确定触发关节或唯一原因。

新增 `RobotStateError` 保留拒绝发送目标时的确切状态，并打印具体年龄、模式和故障。
同帧状态附带可选测量/期望关节速度、历史运动故障、命令成功率、消息时间和机器人时间；
缺失诊断字段不新增运行门槛。现有 0.2 秒、模式 1/2 和故障检查不变。

运行器用有界内存保存最近 100 个控制周期，异常时在机器人清理后写 `fault.json`。
记录输入、测量状态、尝试目标、最后发布目标、阶段、相机帧号和周期间隔；
明确区分异常携带的状态与此前循环状态，以及尝试次数与发布调用返回次数。
发布返回不代表机器人执行。约 50 Hz 的客户端采样不能替代 M70q 完整 1 kHz 轨迹，
两机时间也不能在未校时的情况下直接比较。正常主动退出不生成故障文件。
本次增强诊断，不修改控制方程、速度参数、保护阈值或恢复策略。

### 本地验证

共 **276 项独立测试通过**：SDK/Pinocchio 环境 **267 passed, 9 skipped**（27.09 秒），
上述 9 项视觉测试在 Torch/sklearn 环境 **9 passed**（1.95 秒）。
新增覆盖精确故障样本与较早健康样本不同、发布前拒绝、成功发布后下一目标被拒绝、
预览门控不变、启动时无历史、历史容量/拷贝/严格 JSON、清理先于写入，以及写入失败仍继续清理。
完整抓空重试、原三杯数值回归、无 LB 规则和现有 Docker 测试通过。

未连接机器人或相机，未执行 station GPU 或物理运动验收；诊断不代表本次运动故障已经修复。
station `git pull --ff-only` 后重启实验即可，现有镜像无需重建。

## 2026-12-20：抓杯真机入口取消 LB 门控

当前抓杯入口在候选准备完成后要求摇杆回中一次，随后直接读取摇杆并以新的 A 按下沿确认抓取。
LB 按下、松开或同批次快速切换均不影响摇杆、自动接近、闭合或抓空重试。
启动时已按住的 A 不触发确认；设备输入重新初始化后再次要求回中和新的 A。
首次推杆或新 A 才准备张开夹爪，仅输入就绪不会自动张爪。

真实输入重置仍会中止动作，等待取消得到终态确认后才允许后续张开；
设备断开、状态过期、机器人故障、动作超时及反馈检查继续生效。
原意图核心、A 确认距离、接近路线和抓空重试规则保留；独立 `xbox_teleop.py`
和仿真入口没有修改。界面、启动提示及说明同步更新，`session.json` 和启动事件记录
`requires_lb=false`、`input_policy=neutral_stick_then_direct_a_confirm_v1`，用于区分历史操作规则。

### 本地验证

共 **252 项独立测试通过**，覆盖全部抓杯测试、独立 Xbox、持笔插杯和 Docker 启动测试。
主体环境 **240 passed, 12 skipped**；跳过的 9 项视觉测试在 Torch/sklearn 环境 **9 passed**，
3 项真实 FR3 模型 FK/IK 测试在保留 ROS/Pinocchio 路径后通过（该文件 **7 passed**，其中 4 项已计入主体）。
`git diff --check` 通过。

新增回归覆盖：无需 LB 的回中和 A 按下沿、LB 同批事件无副作用、输入重置与保持按下的 A、
首次张爪等待主动输入、取消终态后的回中恢复、完整无 LB 和反复切换 LB 的抓取/抓空重试、
实验输入规则日志，以及状态过期/通信故障/非控制模式下禁止发布目标。
原三杯数值回归与源代码哈希检查仍通过。

测试使用模拟设备、机器人和 API，没有操作真实机器人、相机或 GPU。此次取消 LB 不修复
M70q 已有的通信故障；现场手柄与实际抓取仍需验证。代码由工作区挂载，station 更新并
重启实验即可，无需重建镜像。

## 2026-12-20：Astra 筛选 mask 与无可行抓姿自动重试

mask 筛选默认模型改为 `gpt-6-astra`，使用 `reasoning_effort=low`、4096 completion
tokens 和 90 秒请求超时，与后段 Astra 语义选点一致。
[官方推理指南](https://developers.openai.com/api/docs/guides/reasoning?api-mode=chat)
说明 Astra 不支持 `none`，因此同时更改请求参数。模型覆盖、原结构化输出契约及同帧缓存校验保留；
明确配置 Luna 时仍使用 `none`。本地 `.env.cups` 不覆盖，旧配置需改值或用环境变量覆盖。

初次准备及确认抓空、张爪后的候选重建，遇到 `NoFeasibleGraspError` 时持续重试：
失败后至少间隔 1 秒，要求帧号递增且采集时间晚于失败时刻，用原跟踪器取得有效新观测。
保持杯子 ID、语义权重、原候选筛选及所有杯子均需有解的规则；不重复 SAM 或任一 VLM 调用。
没有次数上限；成功安装完整抓姿组后停止重算，直到原状态机确认下次需要重建。
用户退出和设备、通信、模型、超时、帧一致性错误继续传播，不按“无解”处理。
真机重试留在原非阻塞控制循环内；首次准备期间不发送动作。
`--check` 仍只检查一次，零候选也不触发无限重试。

### 本地验证

共 **284 项独立测试通过**：SDK/Pinocchio 环境 **275 passed, 9 skipped**（22.33 秒），
上述 9 项视觉测试在视觉环境 **9 passed**（1.89 秒）。`git diff --check` 通过。

新增覆盖：Astra 请求参数、显式模型覆盖及超时诊断；连续四次无解后成功；
初次失败与抓空后失败混合、重试期间持续保持位姿；建点云失败和无效跟踪帧后的恢复；
帧号/采集时间/等待间隔门控；相机和机器人状态过期、手柄断开、用户退出以及模型/协议异常；
完整失败日志、只有成功才安装候选、固定 ID/权重、VLM 各调用一次及夹爪动作顺序不变。
另验证 `--check` 零候选能单次结束。

以上为模拟硬件和 API 响应的离线回归；本轮没有重新调用真实 Astra，没有运行 RTX 5070
推理或操作机器人。Astra 实际 mask 选择质量和延迟、station 多次 GraspNet 重试的 GPU/控制
时序及真实抓取结果仍需现场验证。重试不保证不可达场景最终一定有解。

已有镜像无需重建，`git pull --ff-only` 后设置 `MASK_SELECTION_MODEL=gpt-6-astra` 并重启预览。

## 2026-12-20：补齐 GraspNet 逐阶段及逐杯诊断

用户本次 station 日志显示：关键点 **56 → 11**、Astra 选择两杯成功，
GraspNet 碰撞过滤及 NMS 后有 17 个抓姿，但 `cup_01` 无可见表面归属。
旧日志只保留候选总数，IPC 清理后无法还原这 17 行的位置及此前筛除阶段。
此次为后续运行补齐证据，不声称已恢复旧运行缺失的数组或确定其唯一原因。

每次请求保存 `grasp-diagnostics/attempt-NNNN/`：

- `input.json` / `input.npz`：实际同帧 RGB-D、杯子 mask、点、内外参、输入点云和来源信息。
- `inference.json` / `inference.npz`：实际抽样点云、网络种子及 objectness、解码抓姿、
  碰撞结果、NMS 后抓姿及逐行映射；原库完全相同的重复行映射不确定性明确标注。
- `selection.json`：各阶段全部杯子的表面匹配数量；逐点投影、mask/深度拒绝原因；
  原距离排序、实际验证器调用、宽度/IK 拒绝、未测试候选、间距及回溯结果。
- `grasp_candidates.png`：最终抓姿种子的像素投影，`G` 编号对应最终候选行。

输入先落盘，空结果及普通推理异常保留已完成阶段；归属失败也保留所有杯子诊断。
重试不覆盖前次文件，数组不依赖临时 IPC 文件。选择前核对帧号、时间、RGB-D 摘要、
保存的杯子 mask/关键点和最终抓姿数组。日志写入位于 worker 或已有准备线程。
模型、采样 RNG、碰撞/NMS、2 mm 表面阈值、排序、IK 调用规则和执行状态机没有改变。
`--check` 记录阶段覆盖，仍不调用 VLM、不做此次端点 IK 选择或发送机器人动作。

### 本地验证

共 **273 项独立测试通过**：SDK/Pinocchio 环境 **264 passed, 9 skipped**（12.66 秒），
上述 9 项 Torch/sklearn 视觉测试在视觉环境 **9 passed**（2.03 秒）。
新增覆盖：采样随机序列及输出顺序不变、objectness 全拒、全碰撞、NMS 编号映射、
模型/碰撞阶段异常的部分证据、禁止覆盖、跨帧/数组错配、首杯无归属但次杯有候选、
空结果、实际验证快照、诊断中未执行 IK 的明确标记及 `--check` 的异步完成。
完整 runner/IPC 回归确认抓空重试产生两个独立目录，VLM 调用次数和动作顺序保持一致。

另外将选择器与此前已提交版本比较 200 个确定性合成场景（1–3 杯、候选拒绝与回溯）：
结果或异常文本及验证器调用顺序全部一致。Git diff 与 Python 语法检查通过。
Worker 测试使用模拟的模型/库输出验证真实控制流程，没有执行 CUDA 神经网络推理。
本轮没有连接机器人或相机，station 上的日志完整性、写入耗时和真实模型结果需下次运行确认。

此次仅增加挂载源码与文档，`git pull --ff-only` 后重启原预览命令即可，无需重建镜像。
下次出错时上传整个 session，包含新增 `grasp-diagnostics/` 子目录的全部文件。

## 2026-12-20：恢复三杯任务采点参数并记录合并过程

追查 station 的两个候选点时发现：初次迁移误用了通用默认的每 mask 5 点、
MeanShift 带宽 6 cm。原三杯入口 `configs/cup_pair_scene.py` 调用
`task_config(base, 'cup_tray')`，有效参数实际为每 mask 8 点、带宽 2.5 cm
（基线 `7f1d398` 的 `ReKepLab/ReKep/task_config.py`）。此次恢复这两个任务参数。
之前验证了采点函数的算法，却遗漏了入口配置覆盖；此前记录的“阈值未改”仅适用于
mask 筛选更新相对迁移版的差异，不能证明迁移版阈值与原三杯实验一致。

新增 `raw_keypoints.png`、`numbered_keypoints.png` 和 `keypoint_diagnostics.json`，
保存每 mask 的深度/工作区过滤数量、各轴排除数量、合并前后全部点与对应关系、
实际配置及基线来源、帧号/时间/摘要。报告在 Astra 前落盘，空候选或后段语义失败
也会保留；无需 API 的 `--check` 同样记录，但注明没有测试任务 mask 筛选。
工作区、标定、控制、A/LB 规则、GraspNet 与候选生命周期保持原样。

### 自动化回归

共 **255 项独立测试通过**：SDK/Pinocchio 环境 **246 passed, 9 skipped**（12.30 秒），
需要 Torch/sklearn 的 9 项在视觉环境实际运行并全部通过。
新增覆盖 6 cm 与 2.5 cm 的合并差异、诊断不改变候选坐标/顺序、原始到最终编号映射、
重叠工作区排除计数、实际参数与同帧摘要传递，以及空候选和 Astra 失败前的持久化。
完整 runner 测试确认 `--check` 无 API/动作、抓空重试不重复初始化和写入候选报告。
Git diff 格式检查通过。运行命令沿用下方回归命令。

### 最新 station 帧的离线回放

使用用户上传的 frame 31，冻结 RGB-D 摘要
`4ab8d89cbc7bd025eb09b7c6aae7bc3c258a541d74bc83ef16fd1841a769d4cf`，
以及当时 Luna 保留的 `[2,7,10,4,8,21]`。使用校验后的真实 SAM/DINO 权重在
CPU 重建 masks/特征后缓存，同一份证据分别运行参数对比：

| 每 mask 候选上限 | MeanShift 带宽 | 合并前 → 后 | 黑杯 / 白杯候选 |
|---:|---:|---:|---:|
| 5（迁移旧值） | 6 cm | 30 → 2 | 1 / 1 |
| 5 | 2.5 cm | 30 → 11 | 5 / 6 |
| 8 | 6 cm | 48 → 2 | 1 / 1 |
| 8（原三杯值） | 2.5 cm | 48 → 11 | 4 / 7 |

修改后的实际 `VisionModels.propose` 使用这些缓存的真实 SAM/DINO 输出复核，
得到 **48 → 11**；11 个候选的像素、基座坐标、来源 mask 和编号与修改前
按原三杯参数进行的诊断回放逐项一致。该复核复用真实特征缓存，没有再运行神经网络。
合并前后图像及逐点诊断也已检查。

旧配置的两个最终点与 station 保存的像素、基座坐标、编号及来源 mask 完全一致。
SAM CPU 与 station GPU 分割并非逐像素相同：所选 M21 面积差 1 像素、边框一致，
其余所选 masks 元数据一致；未使用的背景 masks 19/20 顺序不同。
MeanShift 带宽不是严格的两两距离阈值。仅将候选上限改成 8，仍会在 6 cm 合并后只剩两个。

工作区过滤还限制了候选分布：黑杯整物体 M2 有效深度 4410 像素中仅 1412 在工作区内，
白杯 M4 为 9061 → 7911。M2 中低于 x 下界的有 1123，低于 z 下界的有 2922，
两集合重叠，不能相加。此次只记录过滤原因，没有放宽与运动共用的工作区。

本轮没有重新调用 Luna/Astra，也没有连接相机或机器人。11 个是给 Astra 的候选数，
不是最终跟踪点数；两只杯子后段仍各选择一个点。此回放不验证 RTX 5070 上本次更新的输出、
新的语义选点、GraspNet 可行性或物理抓取。此前宽度/IK 拒绝仍需单独验收。

## 2026-12-20：任务相关 mask 筛选

初始化新增 `SAM → Luna 筛选 mask → DINO 采点 → Astra 语义选点`。
Luna 默认 `gpt-6-luna`、`reasoning_effort=none`；后段默认 `gpt-6-astra`。
筛选函数接受任务文本，当前只接入抓杯入口，未接入持笔插杯或新增抓笔动作。
相对当时的 station 迁移版，工作空间、采点算法/阈值、GraspNet 筛选及控制核心保持原样。
之后发现该版采点阈值与原三杯入口有差异，见上方修正记录。

### 自动化回归

共 **247 项独立测试通过**，分两个现有环境运行：

- Python 3.12 + RealSense SDK + Pinocchio 环境：**241 passed, 6 skipped**（15.69 秒）。
  跳过的 6 项需要 Torch/sklearn，在下面的视觉环境实际运行。
- 视觉环境：上述 6 项实际 mask 过滤/CPU 聚类测试 **6 passed**（3.57 秒）。
- 增加终端选择数量输出后，4 项完整 runner/IPC 回归再次通过（9.20 秒）。

```bash
PYTHONPATH="franka_stream:ReKepLab/ReKep:${PYTHONPATH:-}" python -m pytest -q -rs \
  franka_stream/tests docker/tests \
  camera_calibration/test_transform_points.py camera_calibration/test_eye_to_hand.py
# 使用已安装 Torch/sklearn 的视觉 Python 环境运行：
PYTHONPATH="franka_stream:ReKepLab/ReKep:${PYTHONPATH:-}" python -m pytest -q -rs \
  franka_stream/tests/test_cups_vision_masks.py
```

新增覆盖：严格 `segment → propose → initialize` 顺序、帧/时间/摘要绑定、原始 mask ID、
背景 mask 不通过成员关系重新进入、整物体与部件 mask 共存、点位于保留区域、
通用抓杯/笔放杯任务输入、结果缓存、无效/重复/空 ID、拒绝/超时/畸形及非有限 JSON、
失败诊断与凭据脱敏。完整流程验证初始化期间预览继续刷新、筛选失败不进入采点和动作、
抓空重试不重跑任一 VLM、预览不发动作。`--check` 不调用 API，并报告两段语义检查未执行。

### 已有真实图像的离线回放

对用户保存的两次稳定 D405 RGB-D，使用生产代码和清单校验后的 SAM-vit_b、
DINOv2-vits14-reg4 权重，实际调用 Luna 和 Astra。模型推理使用本地 Torch 2.15.0+cpu；
没有连接相机、ROS 或机器人。SAM masks 在前后对比中完全相同，未用模拟模型替代。

| 场景 | SAM masks | Luna 保留 | 原关键点数 → 筛选后 | Luna 单次 API 耗时 | Astra 后段 |
|---|---:|---:|---:|---:|---|
| 稳定 RGB-D 1（frame 30） | 32 | 6 | 36 → 3 | 2.92 秒 | 两杯通过，权重各 0.5 |
| 稳定 RGB-D 2（frame 33） | 28 | 6 | 29 → 2 | 1.90 秒 | 两杯通过，权重各 0.5 |

两次均保留两只杯子及其相关部件；排除了柜子、桌面和机器人 masks。
筛选后的所有关键点都位于保留 masks 内，成员表没有重新引入被排除的 ID。
原全局 MeanShift 的输入减少，因此关键点的具体位置/编号可能变化；算法和阈值未改。
这些单次网络调用耗时不是统计延迟保证，也不代表 station 上的整段初始化速度。
本轮未重测 GraspNet、跟踪或物理抓取；此前候选种子/深度匹配问题不由本次筛选验证解决。

另使用历史 `capture-14` 持笔与双杯 RGB 图像测试通用任务筛选（仅 RGB，无深度或动作验证）。
自动 SAM 的 50 张 masks 与历史人工提示生成的细笔参考 mask 全部零交集；参考 mask 不是独立真值。
任务仅写“将笔放入杯子中”时，Luna 返回了合法 ID，但误把机器人/按钮等部件当作相关对象，
因此这次语义筛选**未通过**。任务补全为“将夹爪已经握住的笔放入桌上的杯子中”后，
Luna 正确返回 `insufficient_evidence`，代码在关键点生成之前停止并保存诊断。
这说明结构校验不保证语义正确，筛选也不能补出 SAM 遗漏的细笔；不能据此宣称插笔流程可用。
本次按约定保持 SAM 算法不变，不静默切换模型、全选 masks 或新增机器人动作。

### station 验收与更新

此次只修改工作区挂载源码与配置模板，无新依赖、模型权重或镜像构建改动。
`git pull --ff-only` 后重启实验即可；本地 API key 和标定文件保留。
已有 `.env.cups` 若设置了旧 `CUPS_MODEL`，需将它改为 `gpt-6-astra` 或用环境变量覆盖。
默认预览会实际验证 Luna/Astra 两段调用；`--check` 仍只验证设备、模型与 ROS 接口。
RTX 5070 上的初始化耗时、当前场景召回率、实际跟踪及抓取仍需 station 验收。

## 2026-12-20：初始化等待稳定 RGB-D

修正启动时直接冻结首张图像的问题：预览持续更新，初始化等待至少 30 份不同的同步帧、
至少 2 秒及连续 15 帧的亮度/深度覆盖稳定；有曝光/增益元数据时同时检查。
保存实际采用的 `initial_rgb.png`、`initial_rgbd.npz` 和 `initial_frame.json`。
等待 30 秒未达标时保存最后一帧诊断并停止，不提交视觉初始化。

完整离线测试 **216 项通过，0 项跳过**（11.21 秒）：

```bash
PYTHONPATH="franka_stream:ReKepLab/ReKep:${PYTHONPATH:-}" python -m pytest -q -rs \
  franka_stream/tests docker/tests \
  camera_calibration/test_transform_points.py camera_calibration/test_eye_to_hand.py
```

使用现有 Python 3.12 测试环境，包含 RealSense SDK 和 Pinocchio。
新增覆盖初始发白后稳定、缓慢漂移、曝光变化、无深度、可选元数据回退、
重复 SDK 帧号、过期帧、超时诊断，以及预览和模型输入的时间关系。
模拟完整流程验证保存的 PNG/NPZ 与实际提交给视觉 worker 的同帧数组完全一致。

本轮未连接真实相机或机器人。D405 实际亮度、稳定阈值和采集耗时仍需在 station 验收；
时间稳定不等于曝光质量、深度精度或标定精度已经验证。此次只改挂载的 Python 源码，
station `git pull --ff-only` 后重启实验即可，无需重建镜像。

## 已完成的本地验证

共 **193 项通过，0 项跳过**，范围包括新的抓杯模块、原 Franka 客户端相关回归、
Docker 启动脚本，以及标定转换/求解工具。

```bash
PYTHONPATH="franka_stream:ReKepLab/ReKep:${PYTHONPATH:-}" python -m pytest -q -rs \
  franka_stream/tests docker/tests \
  camera_calibration/test_transform_points.py camera_calibration/test_eye_to_hand.py
```

开发测试环境：Python 3.12、NumPy 1.26.4、SciPy 1.11.4、OpenCV 4.6.0、
RealSense Python SDK，以及 ROS 环境中的 Pinocchio 4.1.0。测试未连接机器人或相机。
真实 pinned FR3 Hand URDF 在本地导出并参与 FK/IK 测试；没有用简化连杆模型替代。

已覆盖：

- 原控制器/接近路径源码哈希、原三杯 golden trace、单杯及超过三杯。
- 关键点距离排序、mask 归属、2 mm 源深度校验、候选失败退选及多杯间距回溯。
- 单次 VLM 决策、固定对象身份、同帧初始化、递增帧和标定一致性。
- FR3 Hand 轴变换、实际 `F_T_EE`、模型 FK 对齐、实测关节种子的 IK 和原 5 mm/3° 容差。
- A 边沿、LB 释放/重连、首次开手、异步动作拒绝/取消/超时、抓空重试和终态不松手。
- 真实 runner 与两个文件 IPC worker 的模拟完整流程：第一次抓空、张开、取得新帧、
  保留语义重算、第二次夹爪报告完成后进入 `held_unverified`。
- 同一 runner 在预览模式下收到 A 输入也不发送位姿/夹爪命令。
- D405 畸变映射与实际 SDK 数值对比、native depth z-buffer、基座到图像投影和角落输入轴。
- GPU worker 退出处理、会话清理、模型校验、密钥只传 runtime、无 X11 的 `--check`。
- SIGINT/SIGTERM 下先取消动作再关闭 ROS，以及接近阶段按实际经过时间判定超时。

此外完成：四份固定模型源码压缩包的下载与 SHA256 校验、源码 API/依赖检查、
Python 3.12 依赖解析、CPU `grasp-nms` 构建、Python/Bash 语法与 Git diff 检查。
SAM/DINO/Cutie 的九个核心函数与原版本 AST 对照一致；绘图使用合成场景进行过可视检查。

## 尚未在 station 验证

本机没有 Docker、CUDA toolkit 或可用 NVIDIA GPU，因此没有执行新镜像构建、
CUDA PointNet++/KNN 编译、RTX 5070 上的模型推理或真实抓取。
本地 CPU 测试不能证明这些项目通过，也不能证明物理抓取精度或整条机械臂路径可行。

station 更新后执行：

```bash
python3 docker/station.py build runtime vision grasp
python3 docker/station.py setup-cups
python3 docker/station.py cups --check --calibration camera_calibration/baselines/d405_franka_mount03_5poses_v1/calibration.json
```

请把示例标定路径换成实际保留文件。`--check` 使用实际相机/ROS 只读数据，并实际执行
所有视觉模型、GraspNet 和扩展检查；报告保存在该次 session 的 `checks.json`。
模型推理通过后，再按 [运行说明](../franka_stream/Cups-README.md) 查看预览与执行实验。

标定继续使用提供的文件，不会重算或提升其精度认证状态。相机序列号与内参必须匹配，
否则启动检查给出具体差异并停止。
