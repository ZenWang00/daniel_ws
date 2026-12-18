# Daniel 的 station 工作区

Franka、RealSense D405、Xbox、RTX 5070 视觉和离线工具的部署源码。
所有需要的源码都直接包含在这个仓库中，不需要拉取私有子模块。仿真不迁移。

station 固定目录为 `/home/marcomaccarini/shared/daniel_ws`，
`compose.yaml`、`docker/` 和各项目源码目录在同一层。

## 接入现有 station 目录：只做一次

适用于已经从 Drive 复制过文件，或刚运行 `git init`、尚未创建 Git 提交的目录。
在终端的 `$` 提示符下执行：

```bash
daniel_setup="$(mktemp)"
curl -fsSL https://raw.githubusercontent.com/ZenWang00/daniel_ws/main/docker/connect_git.py -o "$daniel_setup" && python3 "$daniel_setup"
cd /home/marcomaccarini/shared/daniel_ws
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
编辑 `docker/.env` 填写实际机器人 IP 和分配给你的 GPU。容器内用户为 `daniel`，
UID/GID 自动匹配当前用户；工作区挂载在 `/workspace/daniel_ws`。

## 使用环境

```bash
python3 docker/station.py run runtime
python3 docker/station.py run vision
python3 docker/station.py run offline
python3 docker/station.py run --devices --gui runtime
```

实机流程见 `docker/ROBOT.md`。真实标定和 API 密钥只保留在 station，公开仓库不包含这些内容。
现有标定目录可继续保留；采集时用 `--calibration` 指定适用于当前安装关系的文件。

直接控制 Franka 仍需验证实时内核、调度权限、专用网络及机器人固件兼容性。
构建镜像和进入 shell 不会自动启动机器人控制。已有的运动限制与标定验证要求仍然适用。

RealSense 的修正配置已通过本地源码编译、安装和 Python 导入验证。
整套镜像构建、GPU、USB 和真实控制时序需要在 station 验证。
源码来源及保留的声明见 `SOURCE-NOTICES.md`。
