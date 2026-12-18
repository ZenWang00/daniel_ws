#!/usr/bin/env bash
set -euo pipefail
[[ "${LIBREALSENSE_REV:?}" =~ ^[0-9a-f]{40}$ ]] || exit 2
[[ "${BUILD_JOBS:-4}" =~ ^[1-9][0-9]*$ ]] || exit 2
source_dir=/opt/daniel/librealsense
git init -q "$source_dir"
git -C "$source_dir" remote add origin https://github.com/realsenseai/librealsense.git
git -C "$source_dir" fetch --depth 1 origin "$LIBREALSENSE_REV"
git -C "$source_dir" checkout --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$LIBREALSENSE_REV"
git -C "$source_dir" submodule update --init --recursive --depth 1
python_install_dir=$("$DANIEL_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/pyrealsense2")')
# The project uses pyrealsense2, not the deprecated pybackend2 module. The pinned
# legacy module fails to compile against overloaded set_pu backend methods.
cmake -S "$source_dir" -B "$source_dir/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DFORCE_RSUSB_BACKEND=ON -DBUILD_WITH_CUDA=OFF \
  -DBUILD_PYTHON_BINDINGS=ON -DBUILD_LEGACY_PYBACKEND=OFF \
  -DPYTHON_EXECUTABLE="$DANIEL_VENV/bin/python" \
  -DPython_EXECUTABLE="$DANIEL_VENV/bin/python" \
  -DPYTHON_INSTALL_DIR="$python_install_dir" \
  -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_GLSL_EXTENSIONS=OFF \
  -DBUILD_TOOLS=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_ROSBAG2=OFF \
  -DCHECK_FOR_UPDATES=OFF -DENABLE_AI_ASSISTANT=OFF -DENABLE_STATS=OFF
cmake --build "$source_dir/build" --parallel "$BUILD_JOBS"
cmake --install "$source_dir/build"
ldconfig
mkdir -p /opt/daniel/manifests
printf '{"git_commit":"%s","version":"2.59.2","backend":"RSUSB","legacy_pybackend":false,"host_udev_rules_installed":false}\n' \
  "$LIBREALSENSE_REV" > /opt/daniel/manifests/realsense.json
"$DANIEL_VENV/bin/python" -c 'import pyrealsense2 as rs; assert rs.__version__.startswith("2.59.2")'
rm -rf "$source_dir"
