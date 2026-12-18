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

The cup experiment ports control, capture-route, candidate selection and visual
tracking from `ZenWang00/master-thesis-workspace` revision
`7f1d398d5dffbc2bec3932f290ef6993c5c8617e`. The control/capture source hashes are
checked by regression tests. Real camera, FR3, Linux IPC and drawing adapters are
in `franka_stream/cups/`; simulation assets and private experiment data are excluded.

SAM, DINOv2, Cutie and GraspNet source revisions and model checksums are recorded
in `docker/cups-models.json`. Builds fetch their original sources and notices.
GraspNet code/models retain the upstream non-commercial-use terms:
https://github.com/graspnet/graspnet-baseline/blob/280c215129f759ed8649cb4e89fc5dfee55f4f80/LICENSE
