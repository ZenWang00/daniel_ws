# Source notes

This repository is a deployment subset of Daniel's project workspace. It vendors the
source needed by the Docker builds so a public clone does not need access to the
original private workspace or its Git submodules. Original commit history and real
experiment/calibration records are not included.

Included source components:

- `franka_stream/`: the project's fork of `paolofrance/franka_stream`, based on
  source revision `c2524de9845341a6323bac309b190d57c3dd3b5c`. The ROS package's
  `package.xml` retains its original maintainer and Apache-2.0 declaration.
- `semantic-shared-control/`: selected `ssc-core` and `vg_pipeline` inputs from
  revision `b045849bbcab624bc17de652b1c206b3a51aa3c2`. The Docker build verifies the
  offline core inputs against `docker/offline-core-manifest.json`.
- `Grasp-Pose-Generation/offline/`: offline runtime inputs from revision
  `409bc2eea2ef179c111a84ecfcc2639e5b078ef4`; included candidate fixtures are synthetic.
- `ReKepLab/`: the project's adapted real-robot keypoint and shared-control subset.
- `camera_calibration/`: calibration acquisition/analysis tools; measured calibration
  baselines are stored locally and ignored by Git.

Source notices and attribution already present in the files are preserved. This
repository does not apply a new blanket license to the combined source tree.
Dependencies fetched during image builds keep their upstream terms; their pinned
sources are documented in `docker/IMAGE-NOTES.md` and the Docker build scripts.
