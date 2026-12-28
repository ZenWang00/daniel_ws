"""Stateful, single-view cup perception worker; no ROS or command imports."""
import argparse
import hashlib
import json

import numpy as np

from .silhouette import measure_opening, measure_tube, measure_vessel

# The cup_pair_scene entry applies task_config(base, "cup_tray") in the original
# master-thesis-workspace@7f1d398. Use its effective task values, not generic YAML.
KEYPOINT_CONFIG_SOURCE = "master-thesis-workspace@7f1d398:ReKepLab/ReKep/task_config.py:cup_tray"
DEFAULT_CONFIG = dict(device="cuda", seed=0, num_candidates_per_mask=8,
                      min_dist_bt_keypoints=.025, max_mask_ratio=.5,
                      bounds_min=[-.2, -1., -.2], bounds_max=[1., .8, 1.2])


def config_overrides(config):
    """Values that differ from KEYPOINT_CONFIG_SOURCE, so logs never credit them to it."""
    return {key: dict(source=DEFAULT_CONFIG.get(key), effective=value)
            for key, value in config.items() if key not in DEFAULT_CONFIG or value != DEFAULT_CONFIG[key]}


def frame_from_request(payload, arrays):
    """Freeze RGB, optical depth and calibration as one named observation."""
    required = ("rgb", "depth", "intrinsic", "T_base_camera")
    view = {name: np.array(arrays[name], copy=True, order="C") for name in required}
    rgb, depth, k, transform = (view[name] for name in required)
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or depth.shape != rgb.shape[:2] or depth.dtype.kind != "f"
            or min(depth.shape) < 14):
        raise ValueError("Expected RGB uint8 HxWx3 and matching optical metre depth")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("Invalid color camera intrinsic matrix")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Invalid optical-to-base rigid transform")
    frame_id = payload["frame_id"]
    captured_at = float(payload["captured_at"])
    if type(frame_id) is not int or frame_id < 0 or not np.isfinite(captured_at):
        raise ValueError("Expected a nonnegative frame ID and finite capture timestamp")
    for value in view.values():
        value.setflags(write=False)
    return dict(frame_id=frame_id, captured_at=captured_at, views=[view])


def frame_digest(frame):
    digest = hashlib.sha256()
    digest.update(json.dumps([frame["frame_id"], frame["captured_at"]]).encode())
    for name, value in sorted(frame["views"][0].items()):
        digest.update(name.encode())
        digest.update(str((value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


class VisionWorker:
    def __init__(self, factory=None):
        self.factory = factory
        self.models = None
        self.initial = None
        self.ids = None
        self.last_frame_id = None
        self.camera_signature = None
        self.last_captured_at = None
        self.config = None
        self.initial_digest = None
        self.mask_ids = None
        self.proposed = False
        self.proposal_members = None
        self.measured = None

    def _model(self, payload):
        config = dict(DEFAULT_CONFIG, **payload.get("config", {}))
        if self.models is None:
            if self.factory is None:
                from .vision_models import VisionModels
                factory = VisionModels
            else:
                factory = self.factory
            self.models = factory(config)
            self.config = config
        elif config != self.config and payload.get("config"):
            raise ValueError("Vision configuration cannot change during a trial")
        return self.models

    def __call__(self, op, payload, arrays):
        if op == "check":
            from .vision_models import check_models
            return check_models(), {}
        model = self._model(payload)
        if op == "segment":
            if self.initial is not None or self.ids is not None:
                raise ValueError("Segment only once per trial; restart worker for a new trial")
            frame = frame_from_request(payload, arrays)
            result = model.segment(frame)
            records = result["masks"]
            if (not isinstance(records, list) or not records
                    or any(not isinstance(record, dict) or type(record.get("mask_id")) is not int
                           or record["mask_id"] < 0 for record in records)
                    or len({record["mask_id"] for record in records}) != len(records)):
                raise ValueError("Segmentation must return distinct original mask IDs")
            self.initial = frame
            self.initial_digest = frame_digest(frame)
            self.mask_ids = {record["mask_id"] for record in records}
            view = frame["views"][0]
            self.camera_signature = (view["depth"].shape, view["intrinsic"].tobytes(),
                                     view["T_base_camera"].tobytes())
            return dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"],
                        frame_sha256=self.initial_digest, masks=records), {
                            "numbered_masks_rgb": result["numbered_masks_rgb"], "rgb": view["rgb"]}
        if op == "propose":
            if self.initial is None or self.proposed or self.ids is not None:
                raise ValueError("Propose exactly once after segmentation")
            if (type(payload.get("frame_id")) is not int
                    or payload["frame_id"] != self.initial["frame_id"]
                    or payload.get("captured_at") != self.initial["captured_at"]
                    or payload.get("frame_sha256") != self.initial_digest):
                raise ValueError("Propose must refer to the exact segmentation frame and digest")
            if arrays and frame_digest(frame_from_request(payload, arrays)) != self.initial_digest:
                raise ValueError("Propose frame differs from the segmentation snapshot")
            selected = payload.get("selected_mask_ids")
            if (not isinstance(selected, list) or not selected
                    or any(type(i) is not int or i not in self.mask_ids for i in selected)
                    or len(set(selected)) != len(selected)):
                raise ValueError("Select distinct existing mask IDs before keypoint proposal")
            frame = self.initial
            result = model.propose(frame, selected)
            members = result["mask_members"]
            if (result["candidates"] and not members) or any(i not in selected for i in members):
                raise ValueError("Keypoint memberships must use only selected masks")
            diagnostics = dict(result["keypoint_diagnostics"],
                               frame_id=frame["frame_id"], captured_at=frame["captured_at"],
                               frame_sha256=self.initial_digest,
                               selected_mask_ids=list(selected),
                               parameter_source=KEYPOINT_CONFIG_SOURCE,
                               parameter_overrides=config_overrides(self.config))
            self.proposed = True
            self.proposal_members = members
            return dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"],
                        frame_sha256=self.initial_digest, candidates=result["candidates"],
                        keypoint_diagnostics=diagnostics,
                        mask_members={str(k): v for k, v in result["mask_members"].items()}), {
                            "numbered_rgb": result["numbered_rgb"],
                            "raw_numbered_rgb": result["raw_numbered_rgb"],
                            "rgb": frame["views"][0]["rgb"]}
        if op == "initialize":
            if self.initial is None or not self.proposed or self.ids is not None:
                raise ValueError("Initialize exactly once after proposal")
            if (type(payload.get("frame_id")) is not int
                    or payload["frame_id"] != self.initial["frame_id"]
                    or ("captured_at" in payload and payload["captured_at"] != self.initial["captured_at"])):
                raise ValueError("Initialize must refer to the proposal frame")
            if arrays:
                frame = frame_from_request(payload, arrays)
                if frame_digest(frame) != frame_digest(self.initial):
                    raise ValueError("Initialize frame differs from the proposal snapshot")
            ids, masks = payload["ids"], payload["mask_ids"]
            if (not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids)
                    or len(set(ids)) != len(ids)
                    or not isinstance(masks, list) or len(masks) != len(ids)
                    or any(type(i) is not int for i in masks)
                    or any(mask not in self.proposal_members or key not in self.proposal_members[mask]
                           for key, mask in zip(ids, masks))):
                raise ValueError("Select distinct original IDs with their owned masks")
            shapes = payload.get("shapes")
            if shapes is not None and (
                    any(mask not in masks for mask in [*(tube["mask_id"] for tube in shapes["tubes"]),
                                                       *shapes["cup_mask_ids"]])
                    or any(key not in ids for tube in shapes["tubes"]
                           for keys in tube.get("axis_ids") or [tube["vessel_ids"]] for key in keys)):
                raise ValueError("Measured objects must be among the tracked masks and keypoints")
            self.measured = shapes
            self.object_ids = list(dict.fromkeys(masks))
            frame = self.initial
            result = model.initialize(frame, masks, ids)
            self.ids = list(ids)
            self.last_frame_id = self.initial["frame_id"]
            self.last_captured_at = self.initial["captured_at"]
            self.initial = None
        elif op == "track":
            if self.ids is None:
                raise ValueError("Initialize before tracking")
            frame = frame_from_request(payload, arrays)
            if frame["frame_id"] <= self.last_frame_id:
                raise ValueError("Tracking frames must advance monotonically")
            if frame["captured_at"] <= self.last_captured_at:
                raise ValueError("Tracking capture timestamps must advance monotonically")
            view = frame["views"][0]
            signature = (view["depth"].shape, view["intrinsic"].tobytes(), view["T_base_camera"].tobytes())
            if signature != self.camera_signature:
                raise ValueError("Camera calibration or image dimensions changed during tracking")
            result = model.track(frame)
            self.last_frame_id = frame["frame_id"]
            self.last_captured_at = frame["captured_at"]
        else:
            raise ValueError(f"Unknown vision operation: {op}")
        if result["frame_id"] != frame["frame_id"] or result["captured_at"] != frame["captured_at"]:
            raise ValueError("Perception returned a different source frame")
        if list(result["ids"]) != self.ids:
            raise ValueError("Perception changed original keypoint identities")
        points, masks = np.asarray(result["points"]), np.asarray(result["masks"])
        if (points.shape != (len(self.ids), 3) or masks.ndim != 3 or masks.dtype != bool
                or masks.shape != (len(self.ids), *frame["views"][0]["depth"].shape)):
            raise ValueError("Invalid tracking result shapes")
        raw_points = np.asarray(result.get("raw_points", points))
        if raw_points.shape != points.shape:
            raise ValueError("Invalid raw keypoint observation shape")
        return dict(frame_id=result["frame_id"], captured_at=result["captured_at"], ids=self.ids,
                    visible=np.isfinite(points).all(axis=1).tolist(),
                    shapes=self._shapes(frame["views"][0], raw_points, result)), {
                        "points": points, "raw_points": raw_points, "masks": masks}

    def _shapes(self, view, points, result):
        """Measure every tube and cup in this frame; an unusable view gives an error text."""
        if self.measured is None:
            return None
        labels = np.asarray(result["labels"])
        camera = view["intrinsic"], view["T_base_camera"]

        def measure(function, mask_id, *extra):
            mask = labels == self.object_ids.index(mask_id)+1
            try:
                shape = function(mask, view["depth"], *camera, *extra)
            except (ValueError, np.linalg.LinAlgError) as error:
                return dict(error=str(error))
            if not all(np.isfinite(value).all() for value in shape.values()):
                return dict(error="Shape measurement is not finite")
            return {key: np.asarray(value).tolist() for key, value in shape.items()}

        def tube(mask_id, axis_ids=None, vessel_ids=None):
            if vessel_ids is not None:
                keypoints = points[[self.ids.index(key) for key in vessel_ids]]
                if not np.isfinite(keypoints).all():
                    return dict(error="Vessel keypoints are not visible")
                return measure(measure_vessel, mask_id, *keypoints)
            pairs = [points[[self.ids.index(key) for key in pair]] for pair in axis_ids]
            ends = next((pair for pair in pairs if np.isfinite(pair).all()), None)
            if ends is None:
                return dict(error="Tube keypoints are not visible")
            return measure(measure_tube, mask_id, *ends)

        return dict(tubes={str(item["mask_id"]): tube(**item) for item in self.measured["tubes"]},
                    cups={str(mask): measure(measure_opening, mask) for mask in self.measured["cup_mask_ids"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        from .vision_models import check_models
        print(json.dumps(check_models(), indent=2))
        return
    if not args.session:
        parser.error("Use --session PATH or --check")
    from .ipc import serve
    serve(args.session, "vision", VisionWorker())


if __name__ == "__main__":
    main()
