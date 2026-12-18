#!/usr/bin/env bash
set -euo pipefail
for name in FRANKA_ROS2_REV LIBFRANKA_REV FRANKA_DESCRIPTION_REV; do
  [[ "${!name}" =~ ^[0-9a-f]{40}$ ]] || { echo "$name must be an exact commit SHA" >&2; exit 2; }
done
[[ "${BUILD_JOBS:-4}" =~ ^[1-9][0-9]*$ ]] || exit 2
checkout() {
  local repo=$1 revision=$2 target=$3
  git init -q "$target"
  git -C "$target" remote add origin "https://github.com/frankarobotics/$repo.git"
  git -C "$target" fetch --depth 1 origin "$revision"
  git -C "$target" checkout --detach FETCH_HEAD
  test "$(git -C "$target" rev-parse HEAD)" = "$revision"
  git -C "$target" submodule update --init --recursive --depth 1
}
cd /opt/daniel/franka_ws
checkout franka_ros2 "$FRANKA_ROS2_REV" src/franka_ros2
checkout libfranka "$LIBFRANKA_REV" src/libfranka
checkout franka_description "$FRANKA_DESCRIPTION_REV" src/franka_description
set +u
source /opt/ros/jazzy/setup.bash
set -u
if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then rosdep init; fi
rosdep update --rosdistro jazzy
# Restrict dependency installation and compilation to the single-arm stack.
# The upstream repository also contains mobile, Gazebo and other sensors.
mapfile -t package_paths < <(colcon list --packages-up-to franka_stream franka_bringup franka_gripper --paths-only)
test "${#package_paths[@]}" -gt 0
apt-get update
rosdep install --from-paths "${package_paths[@]}" --ignore-src --rosdistro jazzy -y \
  -t build -t buildtool -t build_export -t buildtool_export -t exec
CMAKE_BUILD_PARALLEL_LEVEL="$BUILD_JOBS" colcon build --merge-install \
  --executor sequential --packages-up-to franka_stream franka_bringup franka_gripper \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_TESTS=OFF \
               -DBUILD_EXAMPLES=OFF -DBUILD_DOCUMENTATION=OFF
set +u
source /opt/daniel/franka_ws/install/setup.bash
set -u
cmake -S /opt/daniel/reader -B /opt/daniel/reader/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/daniel
cmake --build /opt/daniel/reader/build --parallel "$BUILD_JOBS"
cmake --install /opt/daniel/reader/build
mkdir -p /opt/daniel/manifests
python3 - <<'PY'
import json, os
from pathlib import Path
keys = ("FRANKA_ROS2_REV", "LIBFRANKA_REV", "FRANKA_DESCRIPTION_REV")
Path('/opt/daniel/manifests/franka-sources.json').write_text(json.dumps(
    {"qualification": "candidate; verify robot firmware before use", **{k: os.environ[k] for k in keys}},
    indent=2) + '\n')
PY
dpkg-query -W > /opt/daniel/manifests/dpkg.txt
/opt/daniel/runtime/bin/python -m pip freeze > /opt/daniel/manifests/runtime-python.txt
rm -rf /var/lib/apt/lists/* /opt/daniel/franka_ws/build /opt/daniel/franka_ws/log /opt/daniel/reader/build
