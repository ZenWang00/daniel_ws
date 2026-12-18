# Daniel image build inputs

Build context is the thesis workspace root, not this directory. None of these
images starts a robot controller by default. The Compose/host launcher owns
device assignment, real-time qualification and explicit controller startup.

| Image / target | Interpreter | Purpose |
| --- | --- | --- |
| `Dockerfile.runtime`, `runtime` | `/opt/daniel/runtime/bin/python` | ROS Jazzy, D405, Xbox, calibration and shared-control clients |
| `Dockerfile.runtime`, `franka` | same | Also builds local Franka ROS stack and `/opt/daniel/bin/robot_state_reader` |
| `Dockerfile.vision` | `/opt/daniel/vision/bin/python` | SAM2 / DINOv2 GPU dependencies; invoke keypoints with `--device cuda` |
| `Dockerfile.offline` | `/opt/daniel/offline/bin/python` | Installed, pinned `ssc-core` / `ssc-runtime` software-only workflows |

All images use container user `daniel`, configurable build-time `HOST_UID` /
`HOST_GID`, and workspace `/workspace/daniel_ws`. The common entrypoint
loads available ROS/Franka overlays and executes its arguments. It does not
source the previous PC's SSH/routing setup. No image installs a Docker client,
grants passwordless sudo or needs the host Docker socket.

## Verified source and package choices

- `franka_ros2 v3.5.3`: `6cedf7f1a2ca280c433f643eae697be23eb2a15e`.
- `libfranka 0.20.5`: `3cc708cafa1cdba49ceaab536a14216dfb7bf48a`.
- `franka_description 2.9.0`: `7aeeddc449edf8d62b594f9e36a81da53e7796f9`.
- This robot combination follows the upstream
  [v3.5.3 dependency manifest](https://github.com/frankarobotics/franka_ros2/blob/v3.5.3/dependency.repos).
  It is a build candidate. It has not been matched against the current robot's
  system image or the old robot PC's exact installation. Build args accept only
  full commit SHAs, and installed source/dependency records are retained in
  `/opt/daniel/manifests`.
  The libfranka checkout also fetches the explicit `0.20.5` release tag, which
  its CMake packaging needs for `git describe`. The tag must resolve to the
  pinned commit; changing `LIBFRANKA_REV` requires a matching `LIBFRANKA_TAG`.
  This libfranka revision passed local CMake configuration, a full Release
  build, temporary-prefix installation and shared-library loading on Ubuntu
  24.04 with GCC 13 and ROS Jazzy. This does not verify the full Docker image.
  The single-arm build limits both colcon discovery and rosdep input to ten
  source packages, including the vendored `realtime_tools`. It omits only the
  optional `franka_mobile` and `franka_example_controllers` application keys;
  the project's launch uses its own controller configuration. Gazebo, mobile
  sensors and the ZED kit are outside this profile, including their test-only
  dependency paths. The selected package list is recorded in the image manifest.
- D405 runtime: [librealsense v2.59.2](https://github.com/realsenseai/librealsense/tree/v2.59.2),
  commit `e535e2445cfd00c31f67761ec13e0f99cb31c2dc`, explicitly built with
  `FORCE_RSUSB_BACKEND=ON`. This uses the selected USB device rather than
  assuming `/dev/video0` or a patched host UVC driver. Host USB access rules
  are still required; this build does not install rules on the host.
  Python bindings remain enabled; the unused, deprecated `pybackend2` target
  is disabled. In this pinned source it fails to compile because its `set_pu`
  bindings do not select between overloaded C++ methods. The project imports
  `pyrealsense2`, which does not require the legacy module.
  This corrected RealSense configuration was built on Ubuntu 24.04 with GCC 13
  and Python 3.12, installed into a temporary prefix, and passed Python import
  and an offline pixel-deprojection check. The test skipped the host ldconfig
  refresh and opened no devices; it is not a complete Docker or camera test.
- Vision uses the official PyTorch CUDA 12.8 wheel pair `torch 2.10.0` /
  `torchvision 0.25.0`, available for Python 3.12 x86_64. See
  [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v2100).
  This deliberately replaces the experiment's CPU-only Torch install, while
  retaining its NumPy/SciPy/Transformers and keypoint dependencies.
- Offline uses the package input hashes from `ssc-runtime`'s existing core
  revision `e9f54789b3e62c8bbe01772a3bd96bd581f6fb66`. The current core checkout
  has identical package inputs. A build fails if the pin or these inputs drift;
  it does not silently update the cross-repository dependency.

The primary source/package versions are fixed, but Ubuntu/ROS apt repositories
and transitive Python dependencies are not immutable snapshots. Each completed
build records its resolved package inventory. For bit-for-bit redeployment,
retain the built image digest as well as this source tree. Model weights are
downloaded by existing project code to the mounted cache at runtime; they are
not included in these image builds.

No simulation or inherited Contact-GraspNet server migration is included.
