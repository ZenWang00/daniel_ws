"""Read-only analysis of persisted GraspNet evidence, outside the control loop."""
import json
from pathlib import Path
import re

import numpy as np

from .grasp_selection import audit_visible_cups
from .ipc import atomic_json
from .vision_worker import frame_digest


def rgbd_digest(frame):
    view = {key: frame['arrays'][key] for key in ('rgb', 'depth', 'intrinsic', 'T_base_camera')}
    return frame_digest(dict(frame_id=frame['frame_id'], captured_at=frame['captured_at'], views=[view]))


def json_safe(value):
    """Missing/stale measurements remain explicit null, never invalid JSON NaN."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_evidence(session, sample, detected):
    diagnostic_id = detected['payload']['diagnostics']['diagnostic_id']
    if not isinstance(diagnostic_id, str) or not re.fullmatch(r'(?:attempt|check)-[0-9]{4,}', diagnostic_id):
        raise ValueError('Invalid GraspNet diagnostic ID')
    directory = Path(session)/'grasp-diagnostics'/diagnostic_id
    report = json.loads((directory/'inference.json').read_text())
    source = dict(frame_id=sample['frame']['frame_id'], captured_at=sample['frame']['captured_at'],
                  frame_sha256=rgbd_digest(sample['frame']))
    for key, value in source.items():
        if report.get(key) != value:
            raise ValueError('GraspNet diagnostic evidence belongs to a different RGB-D frame')
    with np.load(directory/'inference.npz', allow_pickle=False) as saved:
        stages = {key: saved[key].copy() for key in saved.files}
    with np.load(directory/'input.npz', allow_pickle=False) as saved:
        saved_frame = dict(sample['frame'], arrays={key: saved[key] for key in
                          ('rgb', 'depth', 'intrinsic', 'T_base_camera')})
        if rgbd_digest(saved_frame) != source['frame_sha256']:
            raise ValueError('Persisted RGB-D arrays differ from their frame digest')
        if not np.array_equal(saved['masks'], sample['masks']) or not np.array_equal(saved['points'], sample['points']):
            raise ValueError('Persisted cup masks/points differ from the selection input')
        stages['input_cloud'] = saved['cloud'].copy()
    if not np.array_equal(stages['final_rows'], detected['arrays']['rows']):
        raise ValueError('Persisted GraspNet rows differ from the selection input')
    return directory, report, stages, source


def stage_memberships(sample, stages, ids, names):
    """Audit every cup at every available stage, even when the first cup has none."""
    results = {}
    for key in ('input_cloud', 'sampled_cloud', 'network_seed_xyz', 'decoded_rows', 'post_collision_rows', 'final_rows'):
        if key not in stages:
            continue
        points = stages[key][:, 13:16] if key.endswith('_rows') else stages[key]
        results[key] = audit_visible_cups(points, sample['frame']['arrays'], sample['masks'],
                                         ids, names, include_rows=key not in ('input_cloud', 'sampled_cloud'))
    if 'network_seed_xyz' in stages and 'objectness_pred' in stages:
        points = stages['network_seed_xyz'][stages['objectness_pred'] != 1]
        results['objectness_rejected_seeds'] = audit_visible_cups(
            points, sample['frame']['arrays'], sample['masks'], ids, names, include_rows=False)
    return results


def save_candidate_image(directory, sample, rows, matching, names):
    """Draw final GraspNet seed projections, labelled by row (not keypoint) ID."""
    from PIL import Image, ImageDraw
    rgb = sample['frame']['arrays']['rgb']
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    palette = ['#ff7043', '#4dc9ff', '#ffe066', '#b48aff']
    cups = matching['cups']
    owners = {}
    for slot, cup in enumerate(cups):
        for index in cup['accepted_row_indices']:
            owners[index] = slot
    for index in range(len(rows)):
        detail = cups[0]['rows'][index] if cups else None
        pixel = detail.get('pixel_rc') if detail else None
        if pixel is None:
            continue
        y, x = pixel
        if not (0 <= x < image.width and 0 <= y < image.height):
            continue
        color = palette[owners[index] % len(palette)] if index in owners else '#999999'
        draw.ellipse((x-3, y-3, x+3, y+3), fill=color, outline='black')
        draw.text((x+4, y-6), f'G{index}', fill=color, stroke_width=1, stroke_fill='black')
    legend = 'GraspNet final seed rows: gray = unmatched; ' + '; '.join(
        f'{name}={cup["accepted_count"]}' for name, cup in zip(names, cups))
    draw.rectangle((0, 0, image.width, 18), fill='black')
    draw.text((3, 3), legend, fill='white')
    image.save(Path(directory)/'grasp_candidates.png')


def save_selection(directory, report):
    atomic_json(Path(directory)/'selection.json', json_safe(report))
