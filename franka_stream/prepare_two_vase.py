#!/usr/bin/env python3
"""Bind measured keypoints to the existing Two-Vase-Tulip input fields."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from pencil_keypoint_audit import audit_pencil
from pencil_mugs_api import validate_roles
from pencil_mugs_geometry import circle_from_rim


def prepare(directory, roles_directory, reference_depth):
    raw=(directory/'keypoints.json').read_bytes()
    report=json.loads(raw)
    roles=json.loads((roles_directory/'roles.json').read_text())
    audit=audit_pencil(report['keypoints'])
    validation=validate_roles(roles,report,hashlib.sha256(raw).hexdigest(),audit)
    if not validation['semantic_valid']:
        raise ValueError('Current keypoints do not yet support the requested semantic roles')
    capture_file=Path(report['capture_directory'])/'capture.json'
    capture_bytes=capture_file.read_bytes()
    if hashlib.sha256(capture_bytes).hexdigest()!=report['capture_sha256']:
        raise ValueError('Capture changed')
    capture=json.loads(capture_bytes)
    measured=capture['robot']['selected_pose']
    transform=np.asarray(measured['T_base_ee'])
    by_id={p['keypoint_id']:p for p in report['keypoints']}
    axis=roles['pencil']
    bottom=by_id[axis['axis_toward_tip_keypoint_id']]['position_base_m']
    top=by_id[axis['axis_from_keypoint_id']]['position_base_m']
    cups=roles['cups']
    mouths=[circle_from_rim([by_id[i]['position_base_m'] for i in c['opening_keypoint_ids']])['center_base_m'] for c in cups]
    used=set(audit['supported_ids'])|{i for c in cups for i in c['opening_keypoint_ids']}
    local={str(i):(transform[:3,:3].T@(np.asarray(by_id[i]['position_base_m'])-transform[:3,3])).tolist()
           for i in audit['supported_ids']}
    return dict(controller='ReKepLab/ReKep/tulip_control.py:TulipControl',
                keypoints_sha256=hashlib.sha256(raw).hexdigest(),
                roles_sha256=hashlib.sha256((roles_directory/'roles.json').read_bytes()).hexdigest(),
                capture_file=str(capture_file),stem_bottom=bottom,stem_top=top,
                point_semantics='Observed tip-side shaft anchor and another shaft point; not inferred physical endpoints',
                tcp_pose=measured['position_m']+measured['quaternion_xyzw'],
                mouths=mouths,bases=(np.asarray(mouths)-[0,0,reference_depth+.022]).tolist(),
                insertion_target=dict(mode='shallow_reference_target',reference_depth_below_rim_m=reference_depth,
                    base_is_measured_floor=False,
                    note='Virtual base parameters retain the original 22 mm offset while stopping the observed shaft anchor just below the rim; actual mug floors are not inferred'),
                camera_right_world=np.asarray(capture['calibration']['T_base_camera'])[:3,0].tolist(),
                objects=[c['object_id'] for c in cups],rim_keypoint_ids=[c['opening_keypoint_ids'] for c in cups],
                tracked_keypoints=[by_id[i] for i in sorted(used)],pencil_in_ee_m=local,
                grasp_release_automatic=False,requires_lb=False)


def controller_configuration(scene):
    source=(Path(__file__).parent/'franka_stream/config/controllers.yaml').read_text()
    # Include the measured start without interpreting the default TCP Z bound
    # as table geometry. This is a session-local file, not a global config edit.
    lower_z=min(.02,float(scene['tcp_pose'][2])-.005)
    source=re.sub(r'workspace_min: \[[^\n]*\]',f'workspace_min: [0.0, -0.70, {lower_z:.8f}]',source)
    settings={'max_linear_velocity':.03,'max_linear_acceleration':.15,'max_linear_jerk':1.,
              'max_angular_velocity':.20,'max_angular_acceleration':.5,'max_angular_jerk':2.}
    for key,value in settings.items():
        source=re.sub(r'(?m)^(\s*'+key+r':)\s*[^\n]*',lambda m:m[1]+f' {value}',source)
    return source


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--keypoints',type=Path,required=True)
    ap.add_argument('--roles',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--reference-depth',type=float,default=.005)
    args=ap.parse_args()
    if not 0<args.reference_depth<=.01:
        ap.error('Use a shallow observed-anchor target of at most 10 mm below the rim')
    scene=prepare(args.keypoints,args.roles,args.reference_depth)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'scene.json').write_text(json.dumps(scene,indent=2,allow_nan=False)+'\n')
    (args.output/'controllers.yaml').write_text(controller_configuration(scene))
    print(json.dumps(dict(output=str(args.output),objects=scene['objects'],mouths=scene['mouths'],
                          requires_lb=False,insertion_target=scene['insertion_target']),indent=2))


if __name__=='__main__':
    main()
