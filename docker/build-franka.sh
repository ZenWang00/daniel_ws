#!/usr/bin/env bash
set -euo pipefail
for name in FRANKA_ROS2_REV LIBFRANKA_REV FRANKA_DESCRIPTION_REV; do
  [[ "${!name}" =~ ^[0-9a-f]{40}$ ]] || { echo "$name must be an exact commit SHA" >&2; exit 2; }
done
[[ "${BUILD_JOBS:-4}" =~ ^[1-9][0-9]*$ ]] || exit 2
: "${LIBFRANKA_TAG:?LIBFRANKA_TAG must name the pinned libfranka release}"
checkout() {
  local repo=$1 revision=$2 target=$3 tag=${4:-}
  git init -q "$target"
  git -C "$target" remote add origin "https://github.com/frankarobotics/$repo.git"
  git -C "$target" fetch --depth 1 origin "$revision"
  git -C "$target" checkout --detach FETCH_HEAD
  test "$(git -C "$target" rev-parse HEAD)" = "$revision"
  if [[ -n "$tag" ]]; then
    # libfranka's CMake packaging runs git describe even when tests are off.
    # A shallow SHA fetch does not include the required release tag.
    git check-ref-format "refs/tags/$tag"
    git -C "$target" fetch --depth 1 origin "refs/tags/$tag:refs/tags/$tag"
    [[ "$(git -C "$target" rev-parse "refs/tags/$tag^{commit}")" == "$revision" ]] || {
      echo "$repo tag $tag does not match pinned commit $revision" >&2
      return 2
    }
  fi
  git -C "$target" submodule update --init --recursive --depth 1
}
cd /opt/daniel/franka_ws
checkout franka_ros2 "$FRANKA_ROS2_REV" src/franka_ros2
checkout libfranka "$LIBFRANKA_REV" src/libfranka "$LIBFRANKA_TAG"
checkout franka_description "$FRANKA_DESCRIPTION_REV" src/franka_description
set +u
source /opt/ros/jazzy/setup.bash
set -u
# This stage runs as root but inherits HOME=/home/daniel from the runtime image.
# Keep build-time rosdep state out of the non-root runtime user's home.
export ROS_HOME=/root/.ros
if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then rosdep init; fi
rosdep update --rosdistro jazzy
# Restrict discovery as well as selection: --packages-up-to also traverses
# upstream test dependencies even when CMake BUILD_TESTING is disabled.
package_paths=(
  src/libfranka
  src/franka_description
  src/franka_ros2/realtime_tools/realtime_tools
  src/franka_ros2/franka_msgs
  src/franka_ros2/franka_hardware
  src/franka_ros2/franka_semantic_components
  src/franka_ros2/franka_robot_state_broadcaster
  src/franka_ros2/franka_gripper
  src/franka_ros2/franka_bringup
  src/franka_stream
)
package_names=()
for path in "${package_paths[@]}"; do
  test -f "$path/package.xml" || { echo "Missing single-arm package: $path" >&2; exit 2; }
  package_names+=("${path##*/}")
done
discovered=$(colcon list --paths "${package_paths[@]}" --names-only | LC_ALL=C sort)
expected=$(printf '%s\n' "${package_names[@]}" | LC_ALL=C sort)
[[ "$discovered" == "$expected" ]] || { echo 'Single-arm package discovery does not match the build profile' >&2; exit 2; }
# franka_bringup declares these optional applications as exec dependencies.
# Our single-arm launch and custom controller configuration do not use them.
optional_app_keys=(franka_mobile franka_example_controllers)
apt-get update
rosdep install --from-paths "${package_paths[@]}" --ignore-src --rosdistro jazzy -y \
  --skip-keys "${optional_app_keys[*]}" \
  -t build -t buildtool -t build_export -t buildtool_export -t exec
CMAKE_BUILD_PARALLEL_LEVEL="$BUILD_JOBS" colcon build --merge-install \
  --paths "${package_paths[@]}" --packages-select "${package_names[@]}" --executor sequential \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_TESTS=OFF \
               -DBUILD_EXAMPLES=OFF -DBUILD_DOCUMENTATION=OFF
set +u
source /opt/daniel/franka_ws/install/setup.bash
set -u
# The planning model uses the same fixed FR3/Hand description as this image.
# It is only a model export; no driver or hardware is started here.
xacro /opt/daniel/franka_ws/install/share/franka_description/robots/fr3/fr3.urdf.xacro \
  hand:=true ee_id:=franka_hand include_self_collision_geometry:=false \
  > /opt/daniel/fr3_hand.urdf
/opt/daniel/runtime/bin/python - <<'PY'
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import pinocchio
path = Path('/opt/daniel/fr3_hand.urdf')
links = {element.get('name') for element in ET.parse(path).findall('link')}
required = {'fr3_link0', 'fr3_link8', 'fr3_hand', 'fr3_hand_tcp', 'fr3_leftfinger', 'fr3_rightfinger'}
assert required <= links, required - links
model = pinocchio.buildModelFromUrdf(str(path))
assert model.nq == 9, model.nq
path.with_suffix('.urdf.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest() + '\n')
PY
cmake -S /opt/daniel/reader -B /opt/daniel/reader/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/daniel
cmake --build /opt/daniel/reader/build --parallel "$BUILD_JOBS"
cmake --install /opt/daniel/reader/build
mkdir -p /opt/daniel/manifests
DANIEL_FRANKA_SOURCE_PACKAGES="${package_names[*]}" \
DANIEL_FRANKA_OPTIONAL_APPS="${optional_app_keys[*]}" python3 - <<'PY'
import json, os
from pathlib import Path
keys = ("FRANKA_ROS2_REV", "LIBFRANKA_REV", "LIBFRANKA_TAG", "FRANKA_DESCRIPTION_REV")
Path('/opt/daniel/manifests/franka-sources.json').write_text(json.dumps(
    {"qualification": "candidate; verify robot firmware before use", **{k: os.environ[k] for k in keys},
     "build_profile": "single-arm",
     "source_packages": os.environ['DANIEL_FRANKA_SOURCE_PACKAGES'].split(),
     "omitted_optional_applications": os.environ['DANIEL_FRANKA_OPTIONAL_APPS'].split()},
    indent=2) + '\n')
PY
dpkg-query -W > /opt/daniel/manifests/dpkg.txt
/opt/daniel/runtime/bin/python -m pip freeze > /opt/daniel/manifests/runtime-python.txt
rm -rf /var/lib/apt/lists/* /opt/daniel/franka_ws/build /opt/daniel/franka_ws/log /opt/daniel/reader/build
