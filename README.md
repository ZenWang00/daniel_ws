# Daniel 的 station 工作区

Franka、RealSense D405、Xbox、RTX 5070 视觉和离线工具的部署源码。
所有需要的源码都直接包含在这个仓库中，不需要拉取私有子模块。仿真不迁移。

station 固定目录为 `/home/marcomaccarini/shared/daniel_ws`，
`compose.yaml`、`docker/` 和各项目源码目录在同一层。

这次迁移只把原来的客户端电脑换成 station：

```text
station / Docker（视觉、相机、手柄、共享控制客户端）
    ↕ ROS 2；SSH 用于原有远程管理
M70q 控制电脑（原有实时控制器）
    ↕ FCI
Franka 控制箱 → FR3
```

沿用原来已成功使用的连接参数：控制电脑 `franka@192.168.50.1`，
控制箱 `172.16.0.2`，ROS domain `77`。station 的专用网卡需要在
`192.168.50.0/24` 网段。实时内核和 FCI 控制仍由 M70q 承担；
station 客户端使用 `client` 入口，不需要通过 `doctor --mode control`。

## 接入现有 station 目录：只做一次

适用于已经从 Drive 复制过文件，或刚运行 `git init`、尚未创建 Git 提交的目录。
在终端的 `$` 提示符下执行：

```bash
cd /home/marcomaccarini/shared/daniel_ws
curl -fsSL https://raw.githubusercontent.com/ZenWang00/daniel_ws/main/docker/connect_git.py -o docker/connect_git.py
python3 docker/connect_git.py
```

脚本连接公开仓库、获取最新代码，并在 `.git/` 中保存覆盖前的源码差异。
本地 `.env`、采集数据、模型缓存和 `camera_calibration/baselines/` 会保留。
如果目录已有本地 Git 提交或连接了其他仓库，脚本会说明情况并停止。

## 以后更新

```bash
cd /home/marcomaccarini/shared/daniel_ws
git pull --ff-only
python3 docker/station.py build
```

拉取公开仓库不需要在 station 登录 GitHub。更新前退出正在使用的容器。
若 Git 报本地源码改动冲突，先保留这些改动再处理；无需删除实验数据或重新下载 Drive 包。

## 从空目录开始

```bash
git clone https://github.com/ZenWang00/daniel_ws.git /home/marcomaccarini/shared/daniel_ws
cd /home/marcomaccarini/shared/daniel_ws
cp -n docker/.env.example docker/.env
python3 docker/station.py doctor --mode vision
python3 docker/station.py build
python3 docker/station.py run vision python docker/verify_cuda.py
```

station 需已有可用的 Docker Engine、Compose、NVIDIA 驱动和 NVIDIA Container Toolkit。
`docker/.env` 中 `DANIEL_ROBOT_PC_IP` 是控制电脑地址，`ROBOT_IP` 是控制箱地址；
两者不要混用。另按实际分配填写 GPU。容器内用户为 `daniel`，
UID/GID 自动匹配当前用户；工作区挂载在 `/workspace/daniel_ws`。

## 接入原来的控制电脑

专用网卡和 SSH 的配置步骤见 [实机连接说明](docker/ROBOT.md#station-连接原来的-m70q)。
网络接通后，在 station 执行：

```bash
python3 docker/station.py doctor --mode client
python3 docker/station.py client
```

`client` 在现有 runtime 镜像中运行命令，并按到控制电脑的直连路由设置
Fast DDS 网卡。它不会启动或部署 M70q 上的控制器，也不会启动本地 FCI。
仅更新这些工作区脚本和说明时，已有镜像无需重新构建。

若 M70q 上的原控制器已经由操作者启动，可以只读检查位姿：

```bash
python3 docker/station.py client python franka_stream/franka_client.py pose
```

SSH 和 Desk 在 station 宿主机上沿用 `franka_stream/franka.sh`；
ROS 客户端在 Docker 中运行。SSH 私钥不需要放进镜像。

## 抓杯实验

原共享控制流程已接入 D405/Franka，当前默认入口抓取一个黑色圆柱体。
原 VLM 规划插花流程迁移为抓管与插杯，使用 `station.py cups --task "抓取黑色管子并将其插入杯子"`。
默认预览，`--live` 执行；已有可用镜像时本次只需更新源码。
完整命令见 [抓管与插杯说明](franka_stream/Tube-Cups-README.md)，
模型准备和旧抓取入口见 [抓取实验说明](franka_stream/Cups-README.md)。

## 其他环境入口

```bash
python3 docker/station.py run runtime
python3 docker/station.py run vision
python3 docker/station.py run offline
python3 docker/station.py run --devices --gui runtime
python3 docker/station.py client --devices --gui
```

实机流程见 `docker/ROBOT.md`。真实标定和 API 密钥只保留在 station，公开仓库不包含这些内容。
现有标定目录可继续保留；采集时用 `--calibration` 指定适用于当前安装关系的文件。

`run` 用于普通环境和本地设备任务；连接 M70q 的 ROS 程序使用 `client`。
只有选择另一个部署方案、让 station 替代 M70q 直接运行 FCI 时，才使用
`control` 入口并检查 station 的实时内核、调度权限及固件兼容性。
构建镜像和进入 shell 不会自动启动机器人控制。

RealSense 的修正配置已通过本地源码编译、安装和 Python 导入验证。
station 侧的容器运行、GPU、USB 和 ROS 通信需要在 station 验证。
源码来源及保留的声明见 `SOURCE-NOTICES.md`。
