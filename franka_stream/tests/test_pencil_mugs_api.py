from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pencil_keypoint_audit import audit_pencil
from pencil_mugs_api import load_config, send_request, validate_roles


def fixture():
    points = []
    for i, xyz in enumerate([[0, 0, 0], [.05, 0, 0], [.1, 0, 0], [.05, .06, 0]]):
        points.append(dict(keypoint_id=i, object_id='pencil', position_base_m=xyz))
    for owner, offset in [('dark_mug', -.15), ('patterned_mug', .15)]:
        for x, y in [[-.03, 0], [0, .03], [.03, 0], [0, -.03]]:
            points.append(dict(keypoint_id=len(points), object_id=owner, position_base_m=[x, y+offset, .1]))
    report = dict(keypoints=points, objects=[dict(object_id=o) for o in ['pencil', 'dark_mug', 'patterned_mug']])
    roles = dict(status='ok', keypoints_sha256='current',
        pencil=dict(reference_keypoint_id=1, axis_from_keypoint_id=0, axis_toward_tip_keypoint_id=2),
        cups=[dict(object_id='dark_mug', opening_keypoint_ids=[4, 5, 6, 7], task_relevance=.5),
              dict(object_id='patterned_mug', opening_keypoint_ids=[8, 9, 10, 11], task_relevance=.5)],
        observation_note='Test-only measured-keypoint fixture')
    return report, roles


class KeypointRoleTests(unittest.TestCase):
    def setUp(self):
        self.report, self.roles = fixture()
        self.audit = audit_pencil(self.report['keypoints'])

    def validate(self, value=None):
        return validate_roles(value or self.roles, self.report, 'current', self.audit)

    def test_straight_shaft_check_flags_background_depth_without_replacing_it(self):
        before = deepcopy(self.report)
        self.assertEqual(self.audit['inconsistent_ids'], [3])
        self.assertEqual(self.audit['supported_ids'], [0, 1, 2])
        self.assertEqual(self.report, before)
        result = self.validate()
        self.assertTrue(result['semantic_valid'])
        self.assertFalse(result['motion_ready'])

    def test_gripper_edge_near_3d_axis_is_rejected_by_image_line(self):
        points=[dict(keypoint_id=i,object_id='pencil',position_base_m=[i*.05,0,0],pixel_yx=p)
                for i,p in enumerate([[0,0],[50,0],[100,0],[80,12]])]
        audit=audit_pencil(points)
        self.assertTrue(audit['axis_supported'])
        self.assertEqual(audit['supported_ids'],[0,1,2])
        self.assertEqual(audit['pixel_inconsistent_ids'],[3])

    def test_invalid_hash_owner_id_and_unreliable_axis_are_rejected(self):
        bad_values = []
        v = deepcopy(self.roles); v['keypoints_sha256'] = 'old'; bad_values.append(v)
        for identifier in (99, True, 4, 3):
            v = deepcopy(self.roles); v['pencil']['reference_keypoint_id'] = identifier; bad_values.append(v)
        v = deepcopy(self.roles); v['cups'][0]['opening_keypoint_ids'] = [4, 4, 6]; bad_values.append(v)
        v = deepcopy(self.roles); v['cups'][0]['opening_keypoint_ids'] = [4, 5, 8]; bad_values.append(v)
        for v in bad_values:
            with self.subTest(v=v), self.assertRaises(ValueError):
                self.validate(v)

    def test_incompatible_rim_depth_is_rejected(self):
        self.report['keypoints'][4]['position_base_m'][2] = .04
        with self.assertRaises(ValueError):
            self.validate()

    def test_insufficient_evidence_never_becomes_usable_roles(self):
        v = dict(status='insufficient_evidence', keypoints_sha256='current', pencil=None, cups=[],
                 observation_note='No reliable rim coverage')
        self.assertFalse(self.validate(v)['semantic_valid'])
        v['pencil'] = self.roles['pencil']
        with self.assertRaises(ValueError):
            self.validate(v)

    def test_missing_key_never_attempts_a_network_call(self):
        with patch('urllib.request.build_opener') as network:
            with self.assertRaises(ValueError):
                send_request({}, {})
            network.assert_not_called()

    def test_config_values_are_parsed_without_shell_execution(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', {}, clear=True):
            path = Path(temp)/'settings'
            path.write_text('OPENAI_API_KEY=\nPENCIL_MUGS_MODEL=$(not-a-shell-command)\n')
            self.assertEqual(load_config(path)['PENCIL_MUGS_MODEL'], '$(not-a-shell-command)')


if __name__ == '__main__':
    unittest.main()
