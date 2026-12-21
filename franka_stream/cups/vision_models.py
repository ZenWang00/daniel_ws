"""Single D405 adaptation of original SAM/DINOreg4/Cutie cup perception.

Source: master-thesis-workspace@7f1d398, cup_pair_vision_models.py.
Models/thresholds are retained; frames are optical-to-base and there is one
measured view, with no simulation coordinates or side-view recovery. Keypoint
clustering follows ReKep: DINO components are joined with 3D position.
"""
from collections import deque
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans, MeanShift
from sklearn.decomposition import PCA


MODEL_DIR = Path(os.getenv("DANIEL_CUP_MODEL_DIR", "/opt/daniel/models"))
SOURCE_DIR = Path(os.getenv("DANIEL_CUP_SOURCE_DIR", "/opt/daniel/cup-sources"))


def _path(variable, default):
    relative = Path(default)
    root = MODEL_DIR if relative.parts[0] == "models" else SOURCE_DIR
    path = Path(os.getenv(variable) or root / Path(*relative.parts[1:]))
    if not path.exists():
        raise FileNotFoundError(f"Missing vision asset {path} ({variable})")
    return path


def _rgb_tensor(rgb, device):
    # Frame buffers can be read-only shared-memory views. Take an owned copy.
    return torch.tensor(np.asarray(rgb), device=device).permute(2, 0, 1).float().div_(255.)


def world_points(view):
    """Measured color-optical metre depth transformed into robot base."""
    depth = np.asarray(view["depth"], dtype=np.float32)
    k = np.asarray(view["intrinsic"])
    pose = np.asarray(view["T_base_camera"], dtype=np.float32)
    rows, cols = np.indices(depth.shape, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0)
    camera = np.stack(((cols-k[0, 2])*z/k[0, 0],
                       (rows-k[1, 2])*z/k[1, 1], z), axis=-1)
    world = (camera @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
    world[~valid] = np.nan
    return world


def _sam_masks(rgb, device):
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    weights = _path("REKEP_SAM_CHECKPOINT", "models/sam_vit_b_01ec64.pth")
    sam = sam_model_registry["vit_b"](checkpoint=str(weights)).eval().to(device)
    generator = SamAutomaticMaskGenerator(sam, points_per_batch=8)
    return [r["segmentation"] for r in generator.generate(np.ascontiguousarray(rgb))]


def _load_dino(device):
    repo = _path("REKEP_DINO_REPO", "src/dinov2")
    weights = _path("REKEP_DINO_CHECKPOINT", "models/dinov2_vits14_reg4_pretrain.pth")
    net = torch.hub.load(str(repo), "dinov2_vits14_reg", source="local", pretrained=False)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval().to(device)


def _load_cutie(device):
    from cutie.inference.inference_core import InferenceCore
    from cutie.inference.utils.args_utils import get_dataset_cfg
    from cutie.model.cutie import CUTIE
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    weights = _path("REKEP_CUTIE_CHECKPOINT", "models/cutie-base-mega.pth")
    from cutie.model import cutie as cutie_module
    cfg_dir = Path(cutie_module.__file__).resolve().parents[1] / "config"
    with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.3"):
        cfg = compose(config_name="eval_config")
    with open_dict(cfg.model):
        cfg.model.resnet_model_path = str(weights.parent)
    get_dataset_cfg(cfg)
    model = CUTIE(cfg).eval()
    model.load_weights(torch.load(weights, map_location="cpu", weights_only=True))
    return InferenceCore(model.to(device), cfg)


def _patch_grid(net, view, device):
    image = _rgb_tensor(view["rgb"], device).unsqueeze(0)
    h, w = image.shape[-2:]
    size = (h // 14 * 14, w // 14 * 14)
    image = F.interpolate(image, size=size, mode="bilinear", align_corners=False, antialias=True)
    mean = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = image.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    tokens = net.forward_features((image - mean) / std)["x_norm_patchtokens"]
    return tokens.transpose(1, 2).reshape(1, -1, size[0] // 14, size[1] // 14).float()


def _sample(grid, pixels, shape):
    """Sample only the required pixel descriptors from the bilinear feature field."""
    xy = torch.as_tensor(pixels[:, ::-1].copy(), device=grid.device).float()
    xy = (xy + .5) * (2 / xy.new_tensor(shape[::-1])) - 1
    sampled = F.grid_sample(grid, xy.reshape(1, 1, -1, 2), align_corners=False,
                            mode="bilinear", padding_mode="border")
    return sampled[0, :, 0, :].T.contiguous()


def _cosine_map(grid, references, shape):
    """Exact cosine of bilinearly interpolated descriptors without H*W*384 storage.

    Each pixel descriptor is a weighted sum of four patch descriptors. Its squared
    norm is the quadratic form of their 4x4 Gram matrix, evaluated on each pixel.
    """
    _, _, gh, gw = grid.shape
    h, w = shape
    y = ((torch.arange(h, device=grid.device) + .5) * gh / h - .5).clamp(0, gh - 1)
    x = ((torch.arange(w, device=grid.device) + .5) * gw / w - .5).clamp(0, gw - 1)
    iy, ix = y.long(), x.long()
    dy, dx = (y - iy)[:, None], (x - ix)[None, :]
    weights = [(1-dy)*(1-dx), (1-dy)*dx, dy*(1-dx), dy*dx]
    padded = F.pad(grid, (0, 1, 0, 1), mode="replicate")[0]
    patches = [padded[:, r:r+gh, c:c+gw] for r, c in ((0,0), (0,1), (1,0), (1,1))]
    norm_sq = grid.new_zeros(shape)
    for i in range(4):
        for j in range(i, 4):
            gram = (patches[i] * patches[j]).sum(0)
            norm_sq += (1 if i == j else 2) * weights[i] * weights[j] * gram[iy[:, None], ix]
    dots = F.conv2d(grid, F.normalize(references, dim=1)[:, :, None, None])
    dots = F.interpolate(dots, size=shape, mode="bilinear", align_corners=False)[0]
    return dots / norm_sq.clamp_min_(1e-12).sqrt_()


# A selected mask lying almost entirely inside a larger one is a part of the same
# object (a rim, a side face), so sampling both would count that region twice.
PART_CONTAINMENT = .9
CLUSTERING = dict(
    method="kmeans_dino_pca_and_base_xyz", feature_components=3, position_components=3,
    normalization="per_axis_min_max_within_mask", representative="nearest_in_dino_components",
    source="ReKepLab/ReKep/keypoint_proposal.py:_cluster_features")


def _unit_range(values):
    """Scale each column to [0, 1] so appearance and position weigh alike."""
    low = values.min(axis=0)
    return (values - low) / np.maximum(values.max(axis=0) - low, 1e-12)


def _whole_object_masks(masks, max_mask_ratio):
    """Keep one whole mask per object; report every nested part that is dropped.

    A mask too large to be sampled cannot absorb a smaller one, otherwise an
    object standing on a selected background would lose its only usable mask.
    """
    kept, dropped = [], []
    for mask_id in sorted(masks, key=lambda i: (-int(masks[i].sum()), i)):
        mask = masks[mask_id]
        area = int(mask.sum())
        for whole in kept:
            if masks[whole].mean() > max_mask_ratio:
                continue
            containment = float((mask & masks[whole]).sum() / area)
            if containment >= PART_CONTAINMENT:
                dropped.append(dict(mask_id=int(mask_id), inside_mask_id=int(whole),
                                    containment=containment, mask_pixels=area))
                break
        else:
            kept.append(mask_id)
    return {i: mask for i, mask in masks.items() if i in kept}, dropped


def _propose_points(grid, xyz, masks, config, diagnostics=None):
    """ReKep clustering (DINO + 3D position) per mask, then global 3D MeanShift.

    Diagnostics observe each stage without changing candidate ordering or IDs.
    When requested, an empty result is returned for the caller to save before
    aborting initialization; callers without diagnostics retain the old error.
    """
    count = config["num_candidates_per_mask"]
    valid_depth = np.isfinite(xyz).all(-1)
    workspace = (valid_depth & (xyz >= config["bounds_min"]).all(-1)
                 & (xyz <= config["bounds_max"]).all(-1))
    proposals = []
    per_mask = []
    for mask_id, mask in masks.items():
        pixels = np.argwhere(workspace & mask)
        valid = valid_depth & mask
        record = dict(mask_id=int(mask_id), mask_pixels=int(mask.sum()),
                      valid_depth_pixels=int(valid.sum()), workspace_pixels=len(pixels),
                      workspace_rejected_pixels=int(valid.sum()) - len(pixels),
                      below_bounds={axis: int((valid & (xyz[..., i] < config["bounds_min"][i])).sum())
                                    for i, axis in enumerate("xyz")},
                      above_bounds={axis: int((valid & (xyz[..., i] > config["bounds_max"][i])).sum())
                                    for i, axis in enumerate("xyz")},
                      raw_candidates=0, merged_source_candidates=0)
        per_mask.append(record)
        if not len(pixels) or mask.mean() > config["max_mask_ratio"]:
            record["skip_reason"] = ("no_workspace_pixels" if not len(pixels)
                                     else "mask_ratio_exceeded")
            continue
        if len(pixels) > count:
            features = _sample(grid, pixels, mask.shape).cpu().numpy()
            reduced = PCA(n_components=3, svd_solver="randomized", random_state=config["seed"]).fit_transform(features)
            reduced = _unit_range(reduced)
            # Appearance alone cannot separate one end of a plain tube from the
            # other; position keeps the clusters spread over the visible object.
            position = _unit_range(xyz[pixels[:, 0], pixels[:, 1]])
            clusters = KMeans(n_clusters=count, n_init=3, random_state=config["seed"]).fit(
                np.hstack([reduced, position]))
            selected = []
            for i, center in enumerate(clusters.cluster_centers_[:, :reduced.shape[1]]):
                members = np.flatnonzero(clusters.labels_ == i)
                if len(members):
                    selected.append(members[np.linalg.norm(reduced[members] - center, axis=1).argmin()])
            pixels = pixels[selected]
        record["raw_candidates"] = len(pixels)
        for row, col in pixels:
            proposals.append(dict(pixel_rc=[int(row), int(col)], world=xyz[row, col].tolist(),
                                  mask_id=mask_id))
    if diagnostics is not None:
        diagnostics.update(
            schema_version=2, effective_config=dict(config), clustering=dict(CLUSTERING),
            coordinate_frame="franka_base", pixel_convention="row_col_in_full_rgb",
            workspace_count_note="Axis rejection counts overlap; valid depth means finite base XYZ.",
            merge_method="global_3d_mean_shift_nearest_original_proposal",
            bandwidth_note="min_dist_bt_keypoints is MeanShift bandwidth, not a pairwise distance guarantee.",
            counts=dict(sampled_masks=len(masks), raw_candidates=len(proposals),
                        merged_candidates=0, merge_centers=0,
                        unique_raw_pixels=len({tuple(p["pixel_rc"]) for p in proposals})),
            per_mask=per_mask,
            raw_candidates=[dict(p, raw_id=i) for i, p in enumerate(proposals)],
            final_candidates=[], merge_centers=[])
    if not proposals:
        if diagnostics is not None:
            diagnostics["empty_reason"] = "SAM proposals contain no valid workspace keypoints"
            return []
        raise ValueError("SAM proposals contain no valid workspace keypoints")
    positions = np.array([p["world"] for p in proposals])
    merged = MeanShift(bandwidth=config["min_dist_bt_keypoints"], n_jobs=1).fit(positions)
    centers = merged.cluster_centers_
    center_sources = [int(np.linalg.norm(positions - center, axis=1).argmin()) for center in centers]
    indices = set(center_sources)
    ordered = sorted(indices, key=lambda i: proposals[i]["pixel_rc"][::-1])
    selected = [dict(proposals[source], id=i) for i, source in enumerate(ordered)]
    if diagnostics is not None:
        source_to_id = {source: i for i, source in enumerate(ordered)}
        diagnostics["counts"].update(merged_candidates=len(selected), merge_centers=len(centers))
        diagnostics["final_candidates"] = [dict(p, source_raw_id=source)
                                            for p, source in zip(selected, ordered)]
        diagnostics["merge_centers"] = [dict(cluster_id=i, world=center.tolist(),
                                              source_raw_id=source, final_id=source_to_id[source])
                                         for i, (center, source) in enumerate(zip(centers, center_sources))]
        for raw, cluster_id in zip(diagnostics["raw_candidates"], merged.labels_):
            raw["merge_cluster_id"] = int(cluster_id)
        for record in per_mask:
            record["merged_source_candidates"] = sum(p["mask_id"] == record["mask_id"] for p in selected)
    return selected


def _annotate(rgb, points, masks, label_field="id", label_prefix="", title=None):
    """Keypoints on the main image and individually labelled SAM masks on crops."""
    main = Image.fromarray(rgb)
    draw = ImageDraw.Draw(main)
    for point in points:
        y, x = point["pixel_rc"]
        label = label_prefix + str(point[label_field])
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
        draw.text((x+3, y-6), label, fill="white", stroke_width=2, stroke_fill="black")
    if title:
        draw.rectangle((0, 0, main.width, 17), fill="black")
        draw.text((3, 2), title, fill="white")
    tile = 128
    cols = max(1, main.width // tile)
    out = Image.new("RGB", (main.width, main.height + tile * math.ceil(len(masks) / cols)), "#222222")
    out.paste(main)
    draw = ImageDraw.Draw(out)
    for idx, (mask_id, mask) in enumerate(masks.items()):
        rows, cols_on_image = np.where(mask)
        # Context and highlight identify a whole object even when SAM also proposed parts.
        y0, x0 = max(0, rows.min()-12), max(0, cols_on_image.min()-12)
        y1, x1 = rows.max()+13, cols_on_image.max()+13
        crop_mask = mask[y0:y1, x0:x1]
        crop = rgb[y0:y1, x0:x1].copy()
        crop[crop_mask] = .64*crop[crop_mask] + .36*np.array([28, 244, 104])
        scale = min((tile - 2) / crop.shape[1], (tile - 21) / crop.shape[0])
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
        preview = Image.fromarray(crop).resize(size, Image.Resampling.BILINEAR)
        detail = ImageDraw.Draw(preview)
        for point in points:
            r, c = point["pixel_rc"]
            if mask[r, c]:
                px, py = (c - x0) * scale, (r - y0) * scale
                detail.ellipse((px-2, py-2, px+2, py+2), fill="red")
                detail.text((px+3, py-6), label_prefix + str(point[label_field]), fill="white",
                            stroke_width=1, stroke_fill="black")
        x, y = idx % cols * tile, main.height + idx // cols * tile
        out.paste(preview, (x, y+18))
        draw.text((x+2, y+2), f"M{mask_id}", fill="white")
    return np.asarray(out)


def _robust_position(xyz):
    if not len(xyz):
        return None
    distances = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
    keep = distances <= max(2 * np.median(distances), 1e-6)
    return xyz[keep].mean(0) if np.any(keep) else None



class VisionModels:
    def __init__(self, config):
        self.config = config
        self.validate_multi_site_geometry = config.get("validate_multi_site_geometry", True)
        if type(self.validate_multi_site_geometry) is not bool:
            raise ValueError("validate_multi_site_geometry must be a boolean")
        self.visual_tracking = True
        self.device = torch.device(os.getenv("REKEP_VISION_DEVICE") or config["device"])
        # Leave cores for the runtime, gamepad polling and GraspNet service.
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.dino = None
        self.cutie = None
        self.ids = []
        self.first_id = None
        self.candidates = None

    @torch.inference_mode()
    def segment(self, frame):
        """Cache SAM's original masks before task-dependent keypoint selection."""
        if self.first_id is not None:
            raise ValueError("Segment only once per trial")
        main = frame["views"][0]
        rgb = np.asarray(main["rgb"])
        # SAM-B's full-image encoder peaks near 2.8 GiB on this scene. Stage
        # this one-shot model on the host if other models occupy the device.
        sam_device = self.device
        if self.device.type == "cuda" and torch.cuda.mem_get_info(self.device.index)[0] < 3.25 * 2**30:
            sam_device = torch.device("cpu")
        print(f"First-frame SAM device: {sam_device}. Cutie device: {self.device}. "
              f"Visual keypoint tracking: {self.visual_tracking}.", flush=True)
        masks = _sam_masks(rgb, sam_device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.masks = {}
        metadata = []
        for mask_id, value in enumerate(masks):
            mask = np.array(value, copy=True)
            if mask.dtype != bool or mask.shape != rgb.shape[:2] or not mask.any():
                raise ValueError("SAM must return nonempty boolean masks in full-image coordinates")
            mask.setflags(write=False)
            self.masks[mask_id] = mask
            rows, cols = np.where(mask)
            metadata.append(dict(mask_id=mask_id, area_px=int(mask.sum()),
                                 bbox_xywh=[int(cols.min()), int(rows.min()),
                                            int(cols.max()-cols.min()+1), int(rows.max()-rows.min()+1)]))
        if not self.masks:
            raise ValueError("SAM returned no masks for task selection")
        self.first_id = frame["frame_id"]
        return dict(masks=metadata, numbered_masks_rgb=_annotate(rgb, [], self.masks))

    @torch.inference_mode()
    def propose(self, frame, selected_mask_ids):
        """Generate points in one whole mask per object the task selector retained."""
        if self.first_id != frame["frame_id"] or self.candidates is not None:
            raise ValueError("Propose exactly once after segmentation of the same frame")
        if (not isinstance(selected_mask_ids, list) or not selected_mask_ids
                or any(type(i) is not int or i not in self.masks for i in selected_mask_ids)
                or len(set(selected_mask_ids)) != len(selected_mask_ids)):
            raise ValueError("Select distinct existing SAM mask IDs before generating keypoints")
        # Filter the stored masks, not only the sampler input: otherwise a removed
        # background mask could re-enter through pixel membership below.
        keep = set(selected_mask_ids)
        self.masks, dropped = _whole_object_masks(
            {i: mask for i, mask in self.masks.items() if i in keep}, self.config["max_mask_ratio"])
        sampled_mask_ids = [int(i) for i in self.masks]
        main = frame["views"][0]
        rgb = np.asarray(main["rgb"])
        self.dino = _load_dino(self.device)
        self.first_grid = _patch_grid(self.dino, main, self.device)
        diagnostics = {}
        self.candidates = _propose_points(self.first_grid, world_points(main), self.masks,
                                          self.config, diagnostics)
        diagnostics["execution_device"] = str(self.device)
        # selected_* is what the VLM kept; sampled_* is what was actually sampled.
        diagnostics["counts"]["selected_masks"] = len(selected_mask_ids)
        diagnostics.update(sampled_mask_ids=sampled_mask_ids, dropped_part_masks=dropped,
                           part_containment_threshold=PART_CONTAINMENT)
        raw_numbered = _annotate(rgb, diagnostics["raw_candidates"], self.masks,
                                 label_field="raw_id", label_prefix="R",
                                 title="Before MeanShift: R = raw candidate ID (not tracking ID)")
        if not self.visual_tracking:
            self.dino = None
            del self.first_grid
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        members = {i: [p["id"] for p in self.candidates if mask[tuple(p["pixel_rc"])]]
                   for i, mask in self.masks.items() if mask.mean() <= self.config["max_mask_ratio"]}
        members = {i: ids for i, ids in members.items() if ids}
        if self.candidates and not members:
            raise ValueError("No SAM object mask covers a valid workspace keypoint")
        for record in diagnostics["per_mask"]:
            record["merged_member_candidates"] = len(members.get(record["mask_id"], []))
        self.masks = {i: self.masks[i] for i in members}
        return dict(numbered_rgb=_annotate(rgb, self.candidates, self.masks),
                    raw_numbered_rgb=raw_numbered, keypoint_diagnostics=diagnostics,
                    candidates=self.candidates, mask_members=members)

    @torch.inference_mode()
    def initialize(self, frame, mask_ids, ids):
        if self.first_id != frame["frame_id"] or not frame["views"]:
            raise ValueError("The original proposal frame is required")
        if len(frame["views"]) != 1:
            raise ValueError("D405 tracking requires exactly one measured view")
        if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= len(self.candidates) for i in ids):
            raise ValueError("Select distinct proposed cup keypoint IDs")
        self.single_mask = False
        mask_ids = list(mask_ids)
        if len(mask_ids) != len(ids) or any(i not in self.masks for i in mask_ids):
            raise ValueError("Each keypoint requires an existing owned SAM mask")
        # One Cutie object per physical mask; several geometric sites can belong
        # to it. Repeated IDs are not overlapping objects.
        distinct_masks = list(dict.fromkeys(mask_ids))
        self.object_labels = np.arange(1, len(distinct_masks) + 1)
        object_label = dict(zip(distinct_masks, self.object_labels))
        self.site_labels = np.array([object_label[i] for i in mask_ids])
        selected_masks = np.stack([self.masks[i] for i in distinct_masks])
        labels = np.where(selected_masks.sum(axis=0) == 1, selected_masks.argmax(axis=0) + 1, 0)
        selected = [self.candidates[i] for i in ids]
        if any(labels[tuple(p["pixel_rc"])] != label for p, label in zip(selected, self.site_labels)):
            raise ValueError("Each keypoint must lie unambiguously on its selected cup mask")
        points = np.array([p["world"] for p in selected], dtype=np.float32)
        self.ids = list(ids)
        self.raw_points = points.copy()
        self.last_sites = points.copy()
        self.multi_site_groups = [np.flatnonzero(self.site_labels == label)
                                  for label in self.object_labels
                                  if np.count_nonzero(self.site_labels == label) > 1]
        self.initial_site_distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
        if self.visual_tracking:
            self.refs = self._reference_features(frame, points)
            self.history = [deque([p.copy()], maxlen=10) for p in points]
            del self.first_grid
        self.cutie = _load_cutie(self.device)
        self.cutie.step(_rgb_tensor(frame["views"][0]["rgb"], self.device),
                        torch.tensor(labels, device=self.device).long(), objects=self.object_labels.tolist(),
                        force_permanent=True)
        self.masks.clear()
        return self._result(frame, points, labels)

    def _reference_features(self, frame, points):
        sums = self.first_grid.new_zeros((len(points), self.first_grid.shape[1]))
        counts = np.zeros(len(points), dtype=int)
        for n, view in enumerate(frame["views"]):
            grid = self.first_grid if n == 0 else _patch_grid(self.dino, view, self.device)
            xyz = world_points(view)
            for i, point in enumerate(points):
                pixels = np.argwhere(np.linalg.norm(xyz - point, axis=-1) <= .02)
                if len(pixels):
                    sums[i] += _sample(grid, pixels, xyz.shape[:2]).sum(0)
                    counts[i] += len(pixels)
        if not all(counts):
            raise ValueError("A selected keypoint has no valid RGB-D samples within 2 cm")
        return sums / sums.new_tensor(counts)[:, None]

    def _result(self, frame, points, labels):
        depth = frame["views"][0]["depth"]
        masks = (labels == self.site_labels[:, None, None]) & (np.isfinite(depth) & (depth > 0))
        result = dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"],
                      ids=self.ids.copy(), points=points, raw_points=self.raw_points.copy(),
                      visible=np.isfinite(points).all(axis=1), masks=masks)
        if self.single_mask:
            result["mask"] = masks[0]
        return result

    @torch.inference_mode()
    def track(self, frame):
        points = np.full((len(self.ids), 3), np.nan, dtype=np.float32)
        self.raw_points = points.copy()
        prediction = self.cutie.step(_rgb_tensor(frame["views"][0]["rgb"], self.device))
        # All permanent objects are registered together in label order at initialization.
        labels = prediction.argmax(dim=0).cpu().numpy()
        if self.visual_tracking:
            self._track_keypoints(frame, points, labels)
        return self._result(frame, points, labels)

    def _track_keypoints(self, frame, points, labels):
        if len(frame["views"]) != 1:
            raise ValueError("Tracking requires one D405 view")
        positions = [[] for _ in self.ids]
        scores = [[] for _ in self.ids]
        for index, view in enumerate(frame["views"]):
            xyz = world_points(view)
            grid = _patch_grid(self.dino, view, self.device)
            similarity = _cosine_map(grid, self.refs, xyz.shape[:2])
            valid = torch.as_tensor(np.isfinite(xyz).all(-1), device=self.device)
            similarity.masked_fill_(~valid, -torch.inf)
            if not self.single_mask:
                regions = labels == self.site_labels[:, None, None]
                similarity.masked_fill_(~torch.as_tensor(regions, device=self.device), -torch.inf)
            # Identical DINO features on a tube or cup cannot identify distinct
            # material sites globally. Restrict multi-site associations to their
            # previous local 3-D cells, with a 4 cm search bound. The ordinary
            # one-keypoint-per-object path retains its original matching.
            for group in self.multi_site_groups:
                distances = np.linalg.norm(xyz[None] - self.last_sites[group, None, None], axis=-1)
                nearest = distances.argmin(axis=0)
                for local_index, site in enumerate(group):
                    distance = distances[local_index]
                    allowed = (nearest == local_index) & (distance <= .04)
                    similarity[site].masked_fill_(~torch.as_tensor(allowed, device=self.device), -torch.inf)
                    # Resolve near-identical feature scores locally instead of
                    # averaging arbitrary far-apart pixels on a uniform object.
                    penalty = np.nan_to_num(.10 * (distance / .04) ** 2, nan=0.)
                    similarity[site] -= torch.as_tensor(penalty, device=self.device)
            top, indices = similarity.flatten(1).topk(min(100, valid.numel()), dim=1)
            for i, (values, flat_pixels) in enumerate(zip(top.cpu().numpy(), indices.cpu().numpy())):
                keep = values >= .6
                positions[i].append(xyz.reshape(-1, 3)[flat_pixels[keep]])
                scores[i].append(values[keep])
        for i in range(len(points)):
            order = np.argsort(np.concatenate(scores[i]))[-100:]
            observation = _robust_position(np.concatenate(positions[i])[order])
            if observation is None:
                self.history[i].clear()
            else:
                self.raw_points[i] = observation
                self.history[i].append(observation)
                points[i] = np.mean(self.history[i], axis=0)
        for group in self.multi_site_groups:
            observed = self.raw_points[group]
            finite = np.isfinite(observed).all(axis=1)
            pairs = finite[:, None] & finite[None, :]
            measured = np.linalg.norm(observed[:, None] - observed[None, :], axis=-1)
            reference = self.initial_site_distances[np.ix_(group, group)]
            tolerance = np.maximum(.008, .2 * reference)
            if (self.validate_multi_site_geometry
                    and np.any(pairs & (np.abs(measured - reference) > tolerance))):
                # Do not present collapsed/swapped anchors as usable insertion
                # geometry, or feed the rejected observation into later seeds.
                self.raw_points[group] = np.nan
                points[group] = np.nan
                for site in group:
                    self.history[site].clear()
            else:
                # Functional landmark experiments retain the current local
                # RGB-D estimate without certifying a rigid object shape.
                self.last_sites[group[finite]] = observed[finite]


@torch.inference_mode()
def check_models():
    """Exercise all fixed models on CUDA without opening any hardware."""
    if not torch.cuda.is_available():
        raise RuntimeError("Cup vision requires CUDA for this validation")
    from segment_anything import SamPredictor, sam_model_registry
    device = torch.device("cuda")
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[32:96, 32:96] = [160, 90, 40]
    sam = sam_model_registry["vit_b"](checkpoint=str(_path(
        "REKEP_SAM_CHECKPOINT", "models/sam_vit_b_01ec64.pth"))).eval().to(device)
    predictor = SamPredictor(sam)
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(point_coords=np.array([[64, 64]]),
                                         point_labels=np.array([1]), multimask_output=False)
    if not np.isfinite(scores).all() or masks.shape[-2:] != (128, 128):
        raise RuntimeError("SAM CUDA inference produced invalid output")
    del predictor, sam
    torch.cuda.empty_cache()
    dino = _load_dino(device)
    features = _patch_grid(dino, {"rgb": rgb}, device)
    if not torch.isfinite(features).all():
        raise RuntimeError("DINO CUDA inference produced invalid output")
    del dino, features
    torch.cuda.empty_cache()
    cutie = _load_cutie(device)
    labels = torch.zeros((128, 128), dtype=torch.long, device=device)
    labels[32:96, 32:96] = 1
    cutie.step(_rgb_tensor(rgb, device), labels, objects=[1], force_permanent=True)
    prediction = cutie.step(_rgb_tensor(rgb, device))
    if not torch.isfinite(prediction).all():
        raise RuntimeError("Cutie CUDA inference produced invalid output")
    torch.cuda.synchronize()
    del cutie, prediction, labels
    torch.cuda.empty_cache()
    return dict(ready=True, device=torch.cuda.get_device_name(0), torch=torch.__version__,
                cuda=torch.version.cuda, models=["SAM-vit_b", "DINOv2-vits14-reg4", "Cutie-base-mega"],
                validation="CUDA model inference on synthetic images; no camera or robot")
