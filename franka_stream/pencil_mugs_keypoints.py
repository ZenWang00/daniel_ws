#!/usr/bin/env python3
"""Run the existing SAM2 + ReKep DINOv2 proposer on a saved real RGB-D capture.

Only 2D object boxes/foreground prompts are supplied externally. Numbered 2D
keypoints are selected by DINOv2 feature clustering; every 3D coordinate comes
from measured native depth transformed through SDK extrinsics and the frozen
calibration. Holes are not interpolated, and there is no robot command path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np

WORKSPACE = Path(__file__).resolve().parent.parent
for directory in ('semantic-shared-control', 'ReKepLab/ReKep', 'camera_calibration'):
    sys.path.insert(0, str(WORKSPACE / directory))


def rasterize_points(points, texture_uv, height, width):
    """Nearest-pixel native-depth splat, z-buffered in the color optical frame."""
    points, texture_uv = np.asarray(points), np.asarray(texture_uv)
    if points.ndim != 2 or points.shape[1] != 3 or texture_uv.shape != (len(points), 2):
        raise ValueError('Native points and color UV dimensions do not match')
    valid = np.isfinite(points).all(axis=1) & np.isfinite(texture_uv).all(axis=1) & (points[:, 2] > 0)
    xyz, uv = points[valid], texture_uv[valid]
    pixels = np.floor(uv * [width, height] + .5).astype(np.int64)
    valid = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    xyz, pixels = xyz[valid], pixels[valid]
    flat = pixels[:, 1] * width + pixels[:, 0]
    order = np.lexsort((xyz[:, 2], flat))
    ids, first = np.unique(flat[order], return_index=True)
    result = np.full((height * width, 3), np.nan, dtype=np.float32)
    result[ids] = xyz[order[first]]
    return result.reshape(height, width, 3)


def measured_grid(directory, report):
    camera = report['camera']['color_intrinsics']
    grids = [rasterize_points(np.load(directory / f['points_file']), np.load(directory / f['uv_file']),
                             camera['height'], camera['width']) for f in report['frames']]
    if len(grids) < 3:
        raise ValueError('At least three stationary RGB-D frames are required')
    stack = np.stack(grids)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
        deviations = np.linalg.norm(stack - median, axis=-1)
        spread = np.nanmax(deviations, axis=0)
    support = np.isfinite(stack).all(axis=-1).sum(axis=0)
    valid = (support >= max(3, int(np.ceil(.6 * len(grids))))) & (spread <= .005)
    median[~valid] = np.nan
    return median, support, spread


def run(args):
    import cv2
    import torch
    from vg_pipeline.sam2_segment import run_sam2_segmentation, save_mask_png, save_mask_overlay_png
    from keypoint_proposal import KeypointProposer
    from transform_points import transform_points

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    capture_bytes = (args.capture / 'capture.json').read_bytes()
    capture = json.loads(capture_bytes)
    prompts_bytes = args.prompts.read_bytes()
    prompts = json.loads(prompts_bytes)
    if not capture.get('capture_valid') or not capture.get('robot', {}).get('valid'):
        raise ValueError('A valid stationary camera / robot pairing is required')
    digest = hashlib.sha256(capture_bytes).hexdigest()
    if prompts['capture_sha256'] != digest:
        raise ValueError('2D object prompts belong to a different capture')
    for name, expected in capture.get('asset_sha256', {}).items():
        if hashlib.sha256((args.capture / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Capture asset changed: {name}')
    rgb_bgr = cv2.imread(str(args.capture / capture['frames'][0]['color_file']))
    if rgb_bgr is None:
        raise ValueError('Captured RGB image is missing')
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    start = time.monotonic()
    points_color, support, spread = measured_grid(args.capture, capture)
    points_base = np.full(points_color.shape, np.nan)
    valid = np.isfinite(points_color).all(axis=-1)
    points_base[valid] = transform_points(capture['calibration'], points_color[valid])
    segmap = np.zeros(rgb.shape[:2], dtype=np.int32)
    records = []
    objects = prompts['objects']
    if not objects or len({o['object_id'] for o in objects}) != len(objects):
        raise ValueError('Expected distinct object IDs')
    for slot, obj in enumerate(objects, 1):
        print(f'SAM2: {obj["object_id"]} ({args.device})', flush=True)
        t0 = time.monotonic()
        result = run_sam2_segmentation(rgb, box=tuple(obj['box_yxyx']), point=tuple(obj['point_yx']),
                                       device=args.device)
        mask = result.mask.astype(bool)
        # Overlap is ambiguous membership, not permission to reassign the
        # previous object's points to the next object.
        if np.any(mask & (segmap > 0)):
            raise ValueError('SAM2 object masks overlap; inspect the segmentation')
        segmap[mask] = slot
        save_mask_png(mask, args.output / f'mask_{slot}.png')
        save_mask_overlay_png(rgb, mask, args.output / f'mask_{slot}_overlay.png')
        measured = int((mask & valid).sum())
        records.append(dict(**obj, mask_id=slot, mask_pixels=int(mask.sum()),
                            stable_depth_pixels=measured, elapsed_s=time.monotonic()-t0))
        if measured < args.candidates:
            raise ValueError(f'{obj["object_id"]}: insufficient directly measured depth in the SAM2 mask')
    np.save(args.output / 'segmap.npy', segmap)
    np.save(args.output / 'points_base.npy', points_base)
    if args.rim_only:
        # Upright mugs: propose points in the measured upper surface band,
        # retaining model-based role assignment rather than labelling it a rim.
        for record in records:
            if record['object_id']=='pencil':
                continue
            slot=record['mask_id']
            measured_mask=(segmap==slot)&valid
            height=float(np.quantile(points_base[:,:,2][measured_mask],.90))
            region=measured_mask&(points_base[:,:,2]>=height-.006)&(points_base[:,:,2]<=height+.010)
            segmap[(segmap==slot)&~region]=0
            record['proposal_region']=dict(kind='measured_upper_surface_band',height_m=height,
                                            lower_offset_m=-.006,upper_offset_m=.010,
                                            pixels=int(region.sum()),semantic_rim_confirmed=False)
        np.save(args.output/'proposal_segmap.npy',segmap)
    print('DINOv2: extracting real-image keypoint candidates', flush=True)
    config = dict(device=args.device, seed=0, bounds_min=[-.2, -1., -.2], bounds_max=[1., .8, 1.2],
                  min_dist_bt_keypoints=args.min_distance, num_candidates_per_mask=args.candidates,
                  max_mask_ratio=.5, mean_shift_jobs=1, annotation_scale=.40)
    t0 = time.monotonic()
    proposer = KeypointProposer(config)
    keypoints, numbered = proposer.get_keypoints(rgb, points_base, segmap,
                                                mask_ids=list(range(1, len(objects)+1)))
    keypoint_records = []
    for idx, (xyz, yx, group) in enumerate(zip(keypoints, proposer.last_keypoint_pixels,
                                            proposer.last_rigid_group_ids)):
        y, x = map(int, yx)
        if not np.isfinite(points_base[y, x]).all():
            raise RuntimeError('Proposer selected a pixel without measured depth')
        keypoint_records.append(dict(keypoint_id=idx, object_id=objects[int(group)]['object_id'],
            pixel_yx=[y, x], position_base_m=xyz.tolist(),
            depth_support_frames=int(support[y, x]), temporal_deviation_m=float(spread[y, x]),
            source='ReKep DINOv2 feature cluster representative + native RGB-D'))
    report = dict(schema_version=1, capture_directory=str(args.capture.resolve()),
        capture_sha256=digest, prompts=json.loads(prompts_bytes),
        calibration_id=capture['calibration']['baseline_id'], calibration_sha256=capture['calibration_sha256'],
        calibration_status=capture['calibration']['status'],
        physical_accuracy_verified=capture['calibration']['physical_accuracy_verified'],
        coordinate_frame='base', units='m', device=args.device, configuration=config,
        objects=records, keypoints=keypoint_records, proposer_elapsed_s=time.monotonic()-t0,
        elapsed_s=time.monotonic()-start, motion_ready=False,
        note='Surface candidates, not yet semantic pen endpoints, cup opening centers, or motion commands')
    (args.output / 'keypoints.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    cv2.imwrite(str(args.output / 'numbered_keypoints.png'), cv2.cvtColor(numbered, cv2.COLOR_RGB2BGR))
    print(json.dumps(dict(keypoints=len(keypoint_records), elapsed_s=report['elapsed_s'],
                          output=str(args.output.resolve()), motion_ready=False), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--prompts', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--candidates', type=int, default=12)
    parser.add_argument('--min-distance', type=float, default=.015, help='candidate separation in metres')
    parser.add_argument('--rim-only', action='store_true', help='focus mug proposals on measured upper surfaces')
    args = parser.parse_args()
    if not 1 <= args.threads <= 8 or not 2 <= args.candidates <= 64:
        parser.error('Use 1-8 CPU threads and 2-64 candidates per mask')
    if not .004 <= args.min_distance <= .03:
        parser.error('Use a candidate separation of 4-30 mm')
    run(args)


if __name__ == '__main__':
    main()
