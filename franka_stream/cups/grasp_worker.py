"""Fixed GraspNet-Baseline inference over measured optical point clouds.

Detector settings follow main@7f1d398 ReKepLab/patches/WSL-GraspNet.md.
This module has no camera, ROS or robot connection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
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


def sample_cloud(cloud, mask=None):
    """Sample the network input, from the marked points only when a mask is given."""
    cloud = np.asarray(cloud, dtype=np.float32)
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud)
            or not np.isfinite(cloud).all() or np.any(cloud[:, 2] <= 0)):
        raise ValueError("GraspNet input must be finite nonempty Nx3 optical points with positive Z, in metres")
    source = cloud
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != (len(cloud),) or not mask.any():
            raise ValueError("GraspNet needs one boolean per cloud point and at least one point in every range")
        source = cloud[mask]
    count = PARAMETERS["num_points"]
    if len(source) >= count:
        indices = np.random.choice(len(source), count, replace=False)
    else:
        indices = np.r_[np.arange(len(source)), np.random.choice(len(source), count-len(source), replace=True)]
    return np.ascontiguousarray(source[indices]), cloud


class GraspWorker:
    def __init__(self, session=None):
        self.net = None
        self.session = Path(session) if session is not None else None

    @staticmethod
    def _record_stage(diagnostics, stage, **arrays):
        if diagnostics is not None:
            diagnostics['arrays'].update({key: np.array(value, copy=True) for key, value in arrays.items()})
            diagnostics['stages'][stage] = 'complete'

    @staticmethod
    def _record_final(diagnostics, rows):
        """Observe the library's NMS result; never substitute a different NMS."""
        if diagnostics is None:
            return
        arrays = diagnostics['arrays']
        decoded = np.asarray(arrays['decoded_rows'], dtype=np.float64)
        collision = arrays['collision_mask']
        used, indices, ambiguous = set(), [], []
        for final_index, row in enumerate(rows):
            matching = np.flatnonzero((decoded == row).all(axis=1) & ~collision)
            matching = [int(index) for index in matching if int(index) not in used]
            source = matching[0] if matching else -1
            if source >= 0:
                used.add(source)
            if len(matching) > 1:
                ambiguous.append(dict(final_index=final_index, equivalent_decoded_indices=matching))
            indices.append(source)
        mapped = all(index >= 0 for index in indices)
        decisions = []
        for index, collided in enumerate(collision):
            reason = ('collision' if collided else 'retained' if index in used
                      else 'nms' if mapped else 'nms_mapping_unknown')
            decisions.append(dict(decoded_index=index, seed_index=int(arrays['decoded_seed_indices'][index]),
                                  disposition=reason))
        diagnostics['decoded_decisions'] = decisions
        for run, summary in enumerate(diagnostics.get('generation_runs', [])):
            own = arrays['decoded_run'] == run
            summary.update(post_collision_rows=int((own & ~collision).sum()),
                           final_rows=sum(index >= 0 and bool(own[index]) for index in indices))
        diagnostics['nms_mapping'] = dict(complete=mapped, equivalent_rows=ambiguous,
                                          note='Identical rows share geometry; first unused exact row is recorded.')
        diagnostics['counts'].update(final_rows=len(rows),
                                     nms_rejected=int((~collision).sum())-len(rows))
        GraspWorker._record_stage(diagnostics, 'nms', final_rows=rows,
                                  final_decoded_indices=np.asarray(indices, dtype=np.int64))

    def _begin_diagnostics(self, payload, arrays):
        from .ipc import atomic_json, _save_arrays
        name = payload.get('diagnostic_id')
        if not isinstance(name, str) or not re.fullmatch(r'(?:attempt|check)-[0-9]{4,}', name):
            raise ValueError('Expected a distinct attempt-NNNN or check-NNNN diagnostic ID')
        if (type(payload.get('frame_id')) is not int or payload['frame_id'] < 0
                or type(payload.get('captured_at')) not in (int, float)
                or not np.isfinite(payload['captured_at'])
                or not isinstance(payload.get('frame_sha256'), str)
                or not re.fullmatch(r'[0-9a-f]{64}', payload['frame_sha256'])):
            raise ValueError('Grasp diagnostics require a valid source frame ID, timestamp and digest')
        relative = Path('grasp-diagnostics') / name
        directory = self.session / relative
        # A second request cannot overwrite an earlier failed attempt's evidence.
        directory.mkdir(parents=True, exist_ok=False)
        atomic_json(directory/'input.json', dict(payload, schema_version=1, arrays_file='input.npz'))
        _save_arrays(directory/'input.npz', arrays)
        return directory, dict(schema_version=1, diagnostic_id=name,
                               frame_id=payload['frame_id'], captured_at=payload['captured_at'],
                               frame_sha256=payload['frame_sha256'], parameters=PARAMETERS,
                               coordinate_frame='camera_color_optical', length_unit='m',
                               status='running', counts={}, stages={}, arrays={})

    @staticmethod
    def _save_diagnostics(directory, diagnostics):
        from .ipc import atomic_json, _save_arrays
        data = diagnostics['arrays']
        _save_arrays(directory/'inference.npz', data)
        report = {key: value for key, value in diagnostics.items() if key != 'arrays'}
        report['arrays_file'] = 'inference.npz'
        report['array_shapes'] = {key: list(value.shape) for key, value in data.items()}
        report['row_layout'] = ['score', 'width_m', 'height_m', 'depth_m',
                                'rotation_3x3_row_major[4:13]', 'optical_seed_xyz[13:16]', 'object_id']
        atomic_json(directory/'inference.json', report)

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

    def detect(self, cloud, diagnostics=None, generation_masks=None):
        """Run the network once per mask, pool the grasps, then filter them together.

        Collisions are always checked against the whole cloud, and NMS removes the
        near-duplicates that different masks propose for the same place.
        """
        masks = [None] if generation_masks is None else list(np.asarray(generation_masks))
        if not masks:
            raise ValueError("GraspNet needs at least one generation range")
        samples = []
        for mask in masks:
            sampled, original = sample_cloud(cloud, mask)
            samples.append(sampled)
        self._record_stage(diagnostics, 'sampling', sampled_cloud=np.concatenate(samples))
        if diagnostics is not None:
            diagnostics['counts'].update(
                input_points=len(original), sampled_points=sum(map(len, samples)), generation_runs=len(masks))
            diagnostics['generation_runs'] = [dict(
                points=len(original) if mask is None else int(np.count_nonzero(mask))) for mask in masks]
        self._load()
        with self.torch.inference_mode():
            endpoints = [self.net({"point_clouds": self.torch.from_numpy(sampled[None]).to("cuda")})
                         for sampled in samples]
            if diagnostics is not None:
                seeds = [e['fp2_xyz'][0].float().detach().cpu().numpy() for e in endpoints]
                scores = [e['objectness_score'][0].float().detach().cpu().numpy() for e in endpoints]
                predicted = np.concatenate([score.argmax(axis=0) for score in scores])
                kept = np.flatnonzero(predicted == 1)
                self._record_stage(diagnostics, 'model_forward', network_seed_xyz=np.concatenate(seeds),
                                   network_seed_run=np.repeat(np.arange(len(seeds)), [len(s) for s in seeds]),
                                   objectness_scores=np.concatenate(scores, axis=1),
                                   objectness_pred=predicted, decoded_seed_indices=kept)
                diagnostics['counts'].update(network_seeds=len(predicted), objectness_retained=len(kept),
                                             objectness_rejected=int((predicted != 1).sum()))
            predictions = [self.decode(e)[0].detach().cpu().numpy() for e in endpoints]
            prediction = np.concatenate(predictions)
        self._record_stage(diagnostics, 'decode', decoded_rows=prediction,
                           decoded_run=np.repeat(np.arange(len(predictions)), [len(p) for p in predictions]))
        if diagnostics is not None:
            for run, decoded in zip(diagnostics['generation_runs'], predictions):
                run['decoded_rows'] = len(decoded)
        if diagnostics is not None:
            diagnostics['counts']['decoded_rows'] = len(prediction)
            mapped = len(diagnostics['arrays']['decoded_seed_indices']) == len(prediction)
            diagnostics['decoded_seed_mapping_complete'] = mapped
            if not mapped:
                diagnostics['arrays']['decoded_seed_indices'] = np.full(len(prediction), -1, dtype=np.int64)
                diagnostics['mapping_warning'] = 'Decode row count differs from pinned objectness selection'
        if not len(prediction):
            rows = np.empty((0, 17), dtype=np.float64)
            self._record_stage(diagnostics, 'collision', collision_mask=np.empty(0, dtype=bool),
                               post_collision_rows=rows)
            if diagnostics is not None:
                diagnostics['counts'].update(collision_rejected=0, post_collision_rows=0)
            self._record_final(diagnostics, rows)
            if diagnostics is not None:
                diagnostics['stages'].update(collision='skipped_empty_input', nms='skipped_empty_input')
            return rows
        group = self.group_type(prediction)
        collision = self.collision_type(original, voxel_size=.01)
        collision_mask = collision.detect(group, approach_dist=.05, collision_thresh=.01)
        group = group[~collision_mask]
        self._record_stage(diagnostics, 'collision', collision_mask=collision_mask,
                           post_collision_rows=group.grasp_group_array)
        if diagnostics is not None:
            diagnostics['counts'].update(collision_rejected=int(np.count_nonzero(collision_mask)),
                                         post_collision_rows=len(group))
        if not len(group):
            rows = np.empty((0, 17), dtype=np.float64)
            self._record_final(diagnostics, rows)
            if diagnostics is not None:
                diagnostics['stages']['nms'] = 'skipped_empty_input'
            return rows
        group = group.nms().sort_by_score()
        rows = np.asarray(group.grasp_group_array, dtype=np.float64).reshape(-1, 17)
        self._record_final(diagnostics, rows)
        if not np.isfinite(rows).all():
            raise RuntimeError("GraspNet produced nonfinite candidate geometry")
        return rows

    def __call__(self, op, payload, arrays):
        if op == "detect":
            summary = None
            generation_masks = arrays.get('generation_masks')
            if self.session is None:
                rows = self.detect(arrays['cloud'], generation_masks=generation_masks)
            else:
                directory, diagnostics = self._begin_diagnostics(payload, arrays)
                try:
                    rows = self.detect(arrays['cloud'], diagnostics, generation_masks)
                    diagnostics['status'] = 'complete'
                except Exception as error:
                    diagnostics.update(status='failed', error=f'{type(error).__name__}: {error}')
                    raise
                finally:
                    self._save_diagnostics(directory, diagnostics)
                relative = directory.relative_to(self.session)
                summary = dict(diagnostic_id=payload['diagnostic_id'], status=diagnostics['status'],
                               counts=diagnostics['counts'], report=str(relative/'inference.json'),
                               arrays=str(relative/'inference.npz'), input_report=str(relative/'input.json'),
                               input_arrays=str(relative/'input.npz'))
            result = dict(frame_id=payload.get("frame_id"), captured_at=payload.get("captured_at"), parameters=PARAMETERS,
                          candidate_count=len(rows))
            if summary is not None:
                result.update(frame_sha256=payload['frame_sha256'], diagnostics=summary)
            return result, {"rows": rows}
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
    worker = GraspWorker(session=args.session)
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
