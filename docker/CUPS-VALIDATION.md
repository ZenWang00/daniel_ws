# 抓杯迁移验证记录

日期：2026-12-18。算法基线：`master-thesis-workspace@7f1d398d5dffbc2bec3932f290ef6993c5c8617e`。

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
