"""Fixed GraspNet-Baseline inference over measured optical point clouds.

Detector settings follow main@7f1d398 ReKepLab/patches/WSL-GraspNet.md.
This module has no camera, ROS or robot connection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


CHECKPOINT_SHA256 = "60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868"
SOURCE_COMMIT = "280c215129f759ed8649cb4e89fc5dfee55f4f80"
PARAMETERS = dict(num_points=20000, input_feature_dim=0, num_view=300,
                  num_angle=12, num_depth=4, cylinder_radius=.05, hmin=-.02,
                  hmax_list=[.01, .02, .03, .04], collision_voxel_m=.01,
                  collision_approach_m=.05, collision_threshold=.01,
                  nms_translation_m=.03, nms_rotation_degrees=30,
                  checkpoint_sha256=CHECKPOINT_SHA256, source_commit=SOURCE_COMMIT)


def sample_cloud(cloud):
    cloud = np.asarray(cloud, dtype=np.float32)
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud)
            or not np.isfinite(cloud).all() or np.any(cloud[:, 2] <= 0)):
        raise ValueError("GraspNet input must be finite nonempty Nx3 optical points with positive Z, in metres")
    count = PARAMETERS["num_points"]
    if len(cloud) >= count:
        indices = np.random.choice(len(cloud), count, replace=False)
    else:
        indices = np.r_[np.arange(len(cloud)), np.random.choice(len(cloud), count-len(cloud), replace=True)]
    return np.ascontiguousarray(cloud[indices]), cloud


class GraspWorker:
    def __init__(self):
        self.net = None

    def _load(self):
        if self.net is not None:
            return
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("GraspNet CUDA is unavailable")
        source = Path(os.environ.get("DANIEL_CUP_SOURCE_DIR", "/opt/daniel/cup-sources")) / "graspnet-baseline"
        for directory in (source, source / "models", source / "utils", source / "pointnet2"):
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
        from graspnet import GraspNet, pred_decode
        from graspnetAPI import GraspGroup
        from collision_detector import ModelFreeCollisionDetector
        checkpoint = Path(os.environ.get("DANIEL_CUP_MODEL_DIR", "/opt/daniel/models")) / "checkpoint-rs.tar"
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("GraspNet checkpoint differs from the original fixed RealSense checkpoint")
        self.torch, self.decode = torch, pred_decode
        self.group_type, self.collision_type = GraspGroup, ModelFreeCollisionDetector
        net = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
                       cylinder_radius=.05, hmin=-.02, hmax_list=[.01, .02, .03, .04],
                       is_training=False).to("cuda")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model_state_dict"])
        self.net = net.eval()

    def detect(self, cloud):
        sampled, original = sample_cloud(cloud)
        self._load()
        with self.torch.inference_mode():
            endpoints = self.net({"point_clouds": self.torch.from_numpy(sampled[None]).to("cuda")})
            prediction = self.decode(endpoints)[0].detach().cpu().numpy()
        if not len(prediction):
            return np.empty((0, 17), dtype=np.float64)
        group = self.group_type(prediction)
        collision = self.collision_type(original, voxel_size=.01)
        collision_mask = collision.detect(group, approach_dist=.05, collision_thresh=.01)
        group = group[~collision_mask]
        if not len(group):
            return np.empty((0, 17), dtype=np.float64)
        group = group.nms().sort_by_score()
        rows = np.asarray(group.grasp_group_array, dtype=np.float64).reshape(-1, 17)
        if not np.isfinite(rows).all():
            raise RuntimeError("GraspNet produced nonfinite candidate geometry")
        return rows

    def __call__(self, op, payload, arrays):
        if op == "detect":
            rows = self.detect(arrays["cloud"])
            return dict(frame_id=payload.get("frame_id"), captured_at=payload.get("captured_at"), parameters=PARAMETERS,
                        candidate_count=len(rows)), {"rows": rows}
        if op == "check":
            # A dense visible front surface exercises CUDA forward and extension paths.
            x, y = np.meshgrid(np.linspace(-.10, .10, 145), np.linspace(-.10, .10, 145))
            cloud = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .4))).astype(np.float32)
            rows = self.detect(cloud)
            # KNN is imported by the network but normally executed only in training.
            # Exercise it explicitly: the extension returns one-based neighbor IDs.
            from knn_modules import knn
            ref = self.torch.tensor([[[0., 1.], [0., 0.], [0., 0.]]], device="cuda")
            query = self.torch.tensor([[[.9], [0.], [0.]]], device="cuda")
            indices = knn(ref, query, k=1)
            if indices.shape != (1, 1, 1) or int(indices.item()) != 2:
                raise RuntimeError("KNN CUDA extension returned an incorrect nearest neighbor")
            fixture = np.r_[.5, .04, .02, .03, np.eye(3).ravel(), [0., 0., .4], -1.]
            group = self.group_type(np.stack([fixture, fixture]))
            if len(group.nms().sort_by_score()) != 1:
                raise RuntimeError("Grasp NMS did not remove a duplicate grasp")
            mask = self.collision_type(cloud, voxel_size=.01).detect(
                group, approach_dist=.05, collision_thresh=.01)
            if np.asarray(mask).shape != (len(group),):
                raise RuntimeError("Grasp collision filter returned an invalid mask")
            self.torch.cuda.synchronize()
            return dict(ready=True, parameters=PARAMETERS, device=self.torch.cuda.get_device_name(0),
                        torch=self.torch.__version__, cuda=self.torch.version.cuda,
                        candidate_count=len(rows), validation="CUDA model/PointNet++/KNN and collision/NMS on synthetic cloud; no hardware"), {}
        raise ValueError(f"Unknown grasp operation: {op}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session")
    parser.add_argument("--cloud", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    worker = GraspWorker()
    if args.check:
        print(json.dumps(worker("check", {}, {})[0], indent=2))
    elif args.cloud is not None and args.output is not None:
        rows = worker.detect(np.load(args.cloud, allow_pickle=False))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, rows, allow_pickle=False)
    elif args.session:
        from .ipc import serve
        serve(args.session, "grasp", worker)
    else:
        parser.error("Use --session, --check, or --cloud INPUT --output OUTPUT")


if __name__ == "__main__":
    main()
