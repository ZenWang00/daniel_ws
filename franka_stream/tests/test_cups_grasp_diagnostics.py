"""Persist the real selection failure with complete evidence and no robot actions."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cups.grasp_diagnostics import rgbd_digest
from cups.grasp_selection import NoFeasibleGraspError
from cups.ipc import atomic_json, _save_arrays
from cups.run import Experiment


def grasp_row(x, width=.03):
    return np.r_[.8, width, .02, .02, np.eye(3).ravel(), [x, 0., .5], -1.]


class GraspDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        args = argparse.Namespace(session=self.tmp.name, headless=True, check=False, live=False,
                                  bounds_min=[-1., -1., 0.], bounds_max=[1., 1., 1.])
        self.experiment = Experiment(args)
        self.addCleanup(self.experiment.close)
        self.experiment.ids, self.experiment.names = [3, 8], ['cup_01', 'cup_02']
        arrays = dict(rgb=np.full((41, 41, 3), 128, np.uint8), depth=np.full((41, 41), .5, np.float32),
                      intrinsic=np.array([[100., 0, 20], [0, 100., 20], [0, 0, 1.]]), T_base_camera=np.eye(4))
        masks = np.zeros((2, 41, 41), bool)
        masks[0, :, :20] = True
        masks[1, :, 20:] = True
        self.sample = dict(frame=dict(frame_id=30, captured_at=52., arrays=arrays), masks=masks,
                           points=np.array([[-.05, 0, .5], [.05, 0, .5]]))
        self.directory = Path(self.tmp.name)/'grasp-diagnostics'/'attempt-0001'
        self.directory.mkdir(parents=True)
        self.source = dict(frame_id=30, captured_at=52., frame_sha256=rgbd_digest(self.sample['frame']))
        self.validator_calls = []
        outer = self

        class Robot:
            def snapshot(self):
                return dict(q=np.zeros(7), F_T_EE=np.eye(4), pose=np.r_[0., 0., .5, 0., 0., 0., 1.],
                            age=0., width=None, width_age=float('inf'))
            def close(self): pass

        class Validator:
            urdf_sha256 = 'fixture-model'
            def __init__(self, *args): pass
            def __call__(self, center, rotation, width, depth):
                outer.validator_calls.append(center.tolist())
                return dict(pregrasp_pose_world=np.r_[center-[.07, 0, 0], 0., 0., 0., 1.],
                            close_pose_world=np.r_[center, 0., 0., 0., 1.])

        self.experiment.robot = Robot()
        self.validator_patch = patch('cups.kinematics.Validator', Validator)
        self.validator_patch.start()
        self.addCleanup(self.validator_patch.stop)

    def evidence(self, rows):
        rows = np.asarray(rows).reshape(-1, 17)
        seeds = np.array([[-.05, 0, .5], [.05, 0, .5]])
        _save_arrays(self.directory/'input.npz', dict(self.sample['frame']['arrays'],
                     cloud=seeds, masks=self.sample['masks'], points=self.sample['points']))
        atomic_json(self.directory/'input.json', self.source)
        _save_arrays(self.directory/'inference.npz', dict(sampled_cloud=seeds,
                     network_seed_xyz=seeds, objectness_pred=np.array([0, 1]),
                     decoded_rows=rows, post_collision_rows=rows, final_rows=rows))
        atomic_json(self.directory/'inference.json', dict(self.source, counts={'final_candidates': len(rows)}))
        return dict(payload=dict(self.source, diagnostics={'diagnostic_id': 'attempt-0001'}), arrays={'rows': rows})

    def test_missing_first_cup_preserves_every_cup_and_stage_without_ik_calls(self):
        response = self.evidence([grasp_row(.05)])
        with self.assertRaisesRegex(NoFeasibleGraspError, 'cup_01'):
            self.experiment.prepare_detected(self.sample, response)
        report = json.loads((self.directory/'selection.json').read_text())
        self.assertEqual(report['status'], 'error')
        self.assertFalse(report['validation_tested'])
        self.assertEqual(self.validator_calls, [])
        self.assertIsNone(report['selection']['robot_snapshot']['width_age'])
        stages = report['stage_surface_matching']
        self.assertEqual([cup['accepted_count'] for cup in stages['network_seed_xyz']['cups']], [1, 1])
        self.assertEqual([cup['accepted_count'] for cup in stages['objectness_rejected_seeds']['cups']], [1, 0])
        self.assertEqual([cup['accepted_count'] for cup in stages['final_rows']['cups']], [0, 1])
        self.assertEqual(stages['final_rows']['cups'][0]['rows'][0]['rejection_reason'], 'outside_mask')
        self.assertEqual(report['selection']['validation']['0']['status'], 'not_tested')
        self.assertTrue((self.directory/'grasp_candidates.png').is_file())
        self.assertTrue((self.directory/'input.npz').is_file())

    def test_success_keeps_original_selection_and_actual_robot_snapshot(self):
        response = self.evidence([grasp_row(-.05), grasp_row(.05)])
        result = self.experiment.prepare_detected(self.sample, response)
        report = json.loads((self.directory/'selection.json').read_text())
        self.assertEqual([g['selected_index'] for g in result], [0, 1])
        self.assertEqual(report['selection']['validator_call_order'], [0, 1])
        self.assertEqual(report['selection']['validator_urdf_sha256'], 'fixture-model')
        self.assertTrue(report['validation_tested'])
        self.assertEqual(report['status'], 'selected')

    def test_no_candidates_survives_as_empty_stage_evidence(self):
        response = self.evidence([])
        with self.assertRaisesRegex(NoFeasibleGraspError, 'no candidates'):
            self.experiment.prepare_detected(self.sample, response)
        report = json.loads((self.directory/'selection.json').read_text())
        self.assertEqual(report['stage_surface_matching']['final_rows']['row_count'], 0)
        self.assertEqual(report['selection']['missing_surface_cups'], ['cup_01', 'cup_02'])
        self.assertTrue((self.directory/'grasp_candidates.png').is_file())

    def test_check_only_reports_coverage_without_validating_or_selecting(self):
        response = self.evidence([grasp_row(.05)])
        result = self.experiment.prepare_detected(self.sample, response, check_only=True)
        self.assertEqual(result['status'], 'check_only')
        report = json.loads((self.directory/'selection.json').read_text())
        self.assertEqual(report['status'], 'check_only')
        self.assertFalse(report['validation_tested'])
        self.assertEqual(self.validator_calls, [])

    def test_cross_frame_or_changed_row_evidence_cannot_be_used(self):
        response = self.evidence([grasp_row(.05)])
        self.sample['frame']['arrays']['rgb'][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'different RGB-D frame'):
            self.experiment.prepare_detected(self.sample, response)
        self.sample['frame']['arrays']['rgb'][0, 0, 0] -= 1
        response['arrays']['rows'][0, 1] += .01
        with self.assertRaisesRegex(ValueError, 'rows differ'):
            self.experiment.prepare_detected(self.sample, response)
        self.assertEqual(self.validator_calls, [])
        self.assertFalse((self.directory/'selection.json').exists())

    def test_mixed_input_snapshot_is_rejected_even_with_unchanged_metadata(self):
        response = self.evidence([grasp_row(.05)])
        with np.load(self.directory/'input.npz', allow_pickle=False) as saved:
            inputs = {key: saved[key].copy() for key in saved.files}
        inputs['depth'][0, 0] += .01
        _save_arrays(self.directory/'input.npz', inputs)
        with self.assertRaisesRegex(ValueError, 'RGB-D arrays differ'):
            self.experiment.prepare_detected(self.sample, response)
        self.assertEqual(self.validator_calls, [])


if __name__ == '__main__':
    unittest.main()
