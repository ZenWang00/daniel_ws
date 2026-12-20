# 抓杯迁移验证记录

日期：2026-12-18。算法基线：`master-thesis-workspace@7f1d398d5dffbc2bec3932f290ef6993c5c8617e`。

## 2026-12-20：任务相关 mask 筛选

初始化新增 `SAM → Luna 筛选 mask → DINO 采点 → Astra 语义选点`。
Luna 默认 `gpt-6-luna`、`reasoning_effort=none`；后段默认 `gpt-6-astra`。
筛选函数接受任务文本，当前只接入抓杯入口，未接入持笔插杯或新增抓笔动作。
工作空间、采点算法/阈值、GraspNet 筛选及控制核心保持原样。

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
