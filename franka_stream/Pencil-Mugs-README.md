# 已持笔、双马克杯：原 Two-Vase 控制器实机接入

本项目使用 `Start-ReKep-Two-Vase-Tulip`，实机入口为 `two_vase_franka.py`，直接导入 `ReKepLab/ReKep/tulip_control.py:TulipControl`。原 `TulipControl` 的改动仅为移除初始笔轴必须朝上的方向限制，仍要求有限、非零的轴；原目标选择、锁定、虚拟游标、入场混合与立笔映射保留。**本机真实 Xbox 左摇杆直接操作，不需要 LB，也不经过网页/HTTP 手柄桥。** 独立 `xbox_teleop.py` 仍要求 LB，不是此实验入口。

本仓库发布代码与离线测试，不包含实机采集、遥测或标定结果。**离线测试通过不代表实机双杯放笔已经验证成功。** 下文说明当前操作接口与已知控制限制。

实验从用户设置的当前持笔姿态开始：铅笔已经夹住、初始不必竖直，两个马克杯是候选目标，Xbox 用于表达方向。手动调整初始姿态后，重新采集配对的相机图像与末端位姿、提取关键点并调用 Astra 分配角色，再准备本轮场景。实际相机标定保存在本机忽略目录，通过 `--calibration` 指定。复用任何标定的前提是相机与基座的相对位置未变；已有文件的暂定或未验证状态不能因迁移而升级。

## 已接通的真实输入

- `pencil_mugs_capture.py` 保存 D405 原始彩色、原始 Z16 深度、SDK 原生三维点、深度到彩色流外参、彩色纹理 UV、时间戳、标定哈希和 Xbox 状态。可用现有只读 SSH reader 或 ROS 订阅配对静止末端位姿；继承标定采样的 1 秒静止窗口、1 mm / 0.2° 和 0.2 秒新鲜度检查。
- `pencil_mugs_keypoints.py` 调用现有 `semantic-shared-control/vg_pipeline/sam2_segment.py` 与 `ReKepLab/ReKep/keypoint_proposal.py`。真实深度通过 SDK 外参进入 `color_optical`，再通过冻结变换进入 `base`。投影空洞保持缺失，不借用附近背景深度；至少三帧支持、跨帧偏差不超过 5 mm 的点才参与提取。
- SAM2 二维物体框与前景提示通过 `object_prompts.json` 提供，必须记录实际来源。提示文件描述图像中的物体区域，不提供关键点三维位置、笔长或杯口三维坐标；当前脚本不会自动调用模型生成物体框。
- 原 DINOv2 提取器增加了 CPU 支持、有限深度过滤、退化维度处理和点的像素/物体编号导出；返回接口仍为 `(keypoints, projected_image)`。新 `keypoint_bounds.py` 使该阶段无需导入 Open3D、Numba 或仿真。
- `pencil_keypoint_audit.py` 只对笔上已提取的三维点做直杆一致性检查。它标记异常点，不改写点、不推算笔尖或总长。VLM 请求带上这些标记。

关键点是表面候选，不自动等于物理端点、杯口中心或机器人 TCP 目标。VLM 从**当前编号点**选择笔轴及两个杯口上的点；不会复用仿真的固定编号。本入口使用 Two-Vase 控制逻辑。

`prepare_two_vase.py` 将通过校验的实测点接到原控制器。笔的低端输入是朝向笔尖的已观测轴点，不冒充物理笔尖。当前实机准备参数为该参考点到杯口下方 5 mm 的浅插入，`bases` 是明确记录的虚拟目标平面，不是未经观测的杯底；原控制器仍保持其 22 mm 偏移、连续高度/姿态变化、目标选择及锁定规则。原入口全程保持夹持，没有自动松爪。

`pencil_mugs_monitor.py` 用本机 D405 的光流对应和原生深度更新杯口，并核对持笔关键点随夹爪的刚体关系。跟踪失效不生成替代关键点；接入层可继续使用先前有效的杯口几何。监控器内部的持笔确认时间窗仍为 2 秒，超时会把视觉观测标为无效；它不再触发接入层的“两秒后退出”。

`prepare_two_vase.py` 同时生成**单次实验配置**，让工作区包含实测起始姿态，避免把原默认 TCP 下限 2 cm 当作桌面高度，或靠底层钳位拉动机器人。不要求用户手动设置最低点，也不修改全局控制器配置。

## 本机运行

这些脚本依赖本仓库中同级的 `ReKepLab/`、`camera_calibration/` 和 `semantic-shared-control/`。在工作区根目录运行；单独克隆 `franka_stream` 不包含这些依赖。station 上使用 `docker/ROBOT.md` 的容器命令；以下 `python` 命令在相应容器内执行。目录参数必须是新的路径，避免覆盖上一轮证据。

```bash
python franka_stream/pencil_mugs_capture.py \
  --calibration camera_calibration/baselines/local/calibration.json \
  --output tmp/pencil-two-mugs/new-capture --robot-source local

python franka_stream/pencil_mugs_keypoints.py \
  --capture tmp/pencil-two-mugs/new-capture \
  --prompts tmp/pencil-two-mugs/new-capture/object_prompts.json \
  --output tmp/pencil-two-mugs/new-keypoints
```

两个命令之间须先为新图像准备 `object_prompts.json`。请将示例标定路径替换成实际保留的本机文件。直接采样要求机器人已启用 FCI、保持 Idle，并使用已部署的只读 reader；station 容器内的本地读取器为 `/opt/daniel/bin/robot_state_reader`。旧 SSH 模式仍支持 `--remote-reader /absolute/path/to/reader`，详见 `camera_calibration/README.md`。如果 holding controller 已运行，改为已配置 ROS 环境中的 `--robot-source ros`。采样程序不会启动控制器、恢复错误、张开夹爪或重做抓取。

物体提示与 `capture.json` 的 SHA256 绑定。新的初始姿态使用新的拍摄、关键点和角色数据。运行中视觉暂时失效的缓存行为见下文；缓存不是对物体仍在原位的确认。生成的 scene/capture 文件引用本地证据路径，搬到另一台机器后需要重新准备，不能只复制 `scene.json`。

station 的视觉依赖由 `vision` 容器提供，采集和 ROS 依赖由 `runtime` 容器提供。首次视觉运行可能下载模型；性能与可用 GPU、输入和缓存有关。

## API 接入

本机配置文件为 `franka_stream/.env.pencil-mugs`，模板为 `.env.pencil-mugs.example`。模板预设 `PENCIL_MUGS_MODEL=gpt-6.3-astra`，用户只需填写 `OPENAI_API_KEY`。文件已加入该子仓库忽略规则，程序只解析 `KEY=value`，不执行 shell 内容。API base 默认为 `https://api.openai.com/v1`；同名环境变量会覆盖文件中的配置。

模板使用 Astra。该步骤发送图像和结构化角色 schema，用于低频场景语义识别；本地深度几何与机器人控制仍由各自模块处理。模型的访问权限和本实验识别结果以实际调用记录为准。

先生成请求，**不联网**：

```bash
python franka_stream/pencil_mugs_api.py \
  --keypoints tmp/pencil-two-mugs/new-keypoints \
  --config franka_stream/.env.pencil-mugs \
  --output tmp/pencil-two-mugs/new-request
```

配置好后，显式加 `--send` 才会提交一次图像请求。缺少 key/model 时在联网前拒绝。输出为请求、响应、角色数据和校验状态；认证头不写入文件。接口使用已有项目采用的 Chat Completions，图像和 JSON schema 格式按 [OpenAI 图像输入文档](https://developers.openai.com/api/docs/guides/images-vision) 与 [Structured Outputs 文档](https://developers.openai.com/api/docs/guides/structured-outputs) 准备。

模型可以返回 `insufficient_evidence`。解析器拒绝旧证据哈希、不存在/跨物体的编号、异常笔点、轴点过近、重复杯口点、明显不相容的杯口高度和不能覆盖二维开口的点分布。通过这些数据检查也始终保持 `motion_ready=false`；它不代表物理碰撞、可达性或定位精度已经验证。

`--send` 成功且 `semantic_valid=true` 后，用对应输出中的 `roles.json` 生成场景和本次控制器参数：

```bash
python franka_stream/prepare_two_vase.py \
  --keypoints tmp/pencil-two-mugs/new-keypoints \
  --roles tmp/pencil-two-mugs/new-request \
  --output tmp/pencil-two-mugs/new-scene
```

若先前已生成不联网的 `new-request`，实际 `--send` 必须改用另一个新输出目录，并同步修改 `--roles`。`prepare_two_vase.py` 生成 `scene.json` 和 `controllers.yaml`，不会启动机器人。`two_vase_session.launch.py` 可为已有 FR3 ROS 栈加载该次 `controllers_yaml`，并关闭 gripper 驱动加载；它不包含自动恢复或回初始姿态步骤。

请求包含原图、编号图和各物体的放大编号视图，避免标号遮住细笔杆或杯沿。笔杆检查同时使用三维一致性和图像直线一致性，以排除误落在夹爪边缘的候选点。杯口候选不足时可以用 `pencil_mugs_keypoints.py --candidates 32 --min-distance 0.005 --rim-only` 聚焦实测上沿区域，但语义是否属于杯沿仍由模型核验，不能把杯内/杯身点强行当杯沿。

## 本地手柄入口

只读测试，完全不连接机器人：

```bash
python franka_stream/two_vase_franka.py \
  --output tmp/pencil-two-mugs/xbox-input-check --duration 10
```

左摇杆映射与原实验相同，为相机画面的右/上方向；死区 0.10。启动时摇杆回中一次即可，之后直接推动，LB 的按下或松开均不影响控制。回中不推进游标、入场混合或目标，也不发送新的位姿；底层在既有参考与超时制动机制下停下，不承诺瞬时机械停止。手柄断连、反馈过期或控制器非 active 会停止输出；视觉失效的行为见下文。实机模式显式使用 `--live --scene .../scene.json`，且需已运行匹配的机器人控制器配置。

实机入口默认虚拟游标速度为 `0.005 m/s`；该参数不是 TCP 速度，原立笔和抬高映射会放大末端速度。接入层在实际反馈落后上一目标超过 6 mm 或 0.04 rad 时暂缓推进原控制器，继续发送已接受目标等实机跟上。候选目标在副本上计算，超过 12 mm 或 0.08 rad 前向距离时不提交游标、信念或混合进度。跟随等待不再按 2 秒退出，但原 20 mm / 0.12 rad 硬检查、反馈时效及控制循环时序检查仍有效。

视觉失效也没有 2 秒退出限制。没有有效观测且没有启动缓存时，等待第一次有效观测；取得后深拷贝杯口和目标几何，遮挡或跟踪失效时使用最近有效缓存，并始终读取**当前**摇杆。回中仍不推进，遮挡期间缓存不会随不可见物体移动而更新。日志区分 `current`、`cached` 和 `unavailable`，并记录缓存年龄；`--duration 0` 持续到用户停止或发生错误。`summary.json` 的 `complete=true` 只表示达到指定运行时长，不表示成功插入。

场景可显式提供 `startup_visual_cache`，用于启动时的遮挡续接：`mouths`、`bases` 为有限 `2×3` 坐标且 base 低于 mouth，`observed_utc` 必须是过去的 UTC 时间，`provenance_file` 必须指向现存的绝对 JSON 路径，`provenance_sha256` 必须与文件一致。程序深拷贝缓存、保留原始观测年龄并在 summary 记录来源，绝不把它标为当前观测。该校验不证明旧几何在当前时刻仍有效；启动缓存也不替代用户调整姿态后的新笔轴与末端初始化。`prepare_two_vase.py` 不自动添加此字段。

`controller_status.py` 每 0.25 秒异步查询 controller manager，并拒绝 inactive、缺失或超过 1 秒的状态。新收到的 pose 消息本身不能证明驱动仍在控制；这一检查用于避免驱动停用后仍显示 ready。

## 已知限制与未完成工作

1. 关节速度、逆解后关节速度/加速度连续性与关节边界仍需要实机验证。本代码没有证明这些限制已满足；发生保护停止后应保留实际日志并分析原因。
2. 当前适配器和 Cartesian Ruckig 控制器没有关节余量、奇异性或碰撞前瞻。会话参数限制的是每个末端分量（平移速度 `0.03 m/s`、旋转速度 `0.2 rad/s`），不能保证逆解后的关节速度符合位置相关约束。实时通信与时序也必须在目标机器验证。
3. 关键点语义通过不等于得到物理笔尖或杯底，缓存也不能感知被遮挡物体的移动。标定状态以本机提供的文件为准，不会自动提升为已验证。需在这些限制内验证实机双杯控制与插入；原入口不自动松爪。

控制几何以当前关键点及其语义角色为输入，不能用临时拟合结果冒充实测关键点。

## 辅助工具的范围

- `held_pencil_geometry.py` 是纯数学的持笔坐标变换和“抬高再转正”**离线预览**。它需要已观测端点，不能从轴点推算笔长，也不检查整臂/夹爪碰撞或可达性；`two_vase_franka.py` 不调用它执行动作。
- `joint_ready.cpp` 是独立的一次性关节工具，复用安装版本 libfranka 的 `examples_common.cpp:MotionGenerator`。它不在 Xbox 实验默认路径中，也不会在启动时自动把机器人复位。`--plan OUTPUT.json --speed 0.05 --start Q1 ... Q7 --target Q1 ... Q7` 完全离线，以 1 ms 采样并每 10 ms 输出关节轨迹。它只检查输入数值有限，不检查目标关节上下限、起始关节速度或碰撞，因而不是自动避碰/可达性回位器。`--read-only HOST` 只读状态；只有显式 `--execute HOST ...` 才控制硬件，并要求 Idle、实测与期望起点误差均小于 0.01 rad，保留 rate limiting，不自动 recover、不修改碰撞/阻抗参数、不动夹爪。该工具须另行链接 libfranka、Eigen 和官方 `examples_common.cpp` 编译，普通 Python 测试不会构建它；离线测试不验证硬件执行模式。
- `pencil_mugs_state_reader.cpp` 读取关节、末端、elbow 和夹爪宽度，用于独立状态检查；它与相机采样使用的持续 reader 接口不同，不应直接替换 `--remote-reader`。

## 验证

```bash
# 在 runtime 容器中运行：
PYTHONPATH=franka_stream python -m unittest discover -s franka_stream/tests -v
python ReKepLab/scripts/test_tulip_control.py
```

测试使用临时目录、假的 Xbox/Franka/监控器与时钟，不打开设备、不请求 API；覆盖无需 LB、回中冻结、启动与长遮挡缓存、超过两秒后恢复、候选拒绝不推进状态、跟随节拍、inactive 驱动及关键点校验。测试环境需 NumPy、SciPy、OpenCV 和 RealSense Python 包（标定模块导入时需要，测试不打开相机）；不需要 GPU 或下载视觉模型。`controller_manager_msgs` 在单元测试中由替身提供，真实运行则需 ROS 消息包。测试通过不等同于实机放笔完成。
