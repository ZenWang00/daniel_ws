"""Observe the production worker pipeline using deterministic CPU model doubles."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cups.grasp_worker import GraspWorker


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def __getitem__(self, index): return Tensor(self.value[index])
    def float(self): return Tensor(self.value.astype(np.float32))
    def detach(self): return self
    def cpu(self): return self
    def to(self, device): return self
    def numpy(self): return self.value
    def argmax(self, dim): return Tensor(self.value.argmax(axis=dim))


class Torch:
    inference_mode = staticmethod(nullcontext)
    from_numpy = staticmethod(Tensor)


def inputs():
    cloud = np.column_stack((np.linspace(0, .04, 5), np.zeros(5), np.full(5, .5))).astype(np.float32)
    return dict(cloud=cloud, rgb=np.zeros((3, 5, 3), np.uint8), depth=np.full((3, 5), .5, np.float32),
                intrinsic=np.eye(3), T_base_camera=np.eye(4), masks=np.ones((1, 3, 5), bool),
                points=np.array([[0., 0., .5]]))


def payload(name='attempt-0001'):
    return dict(diagnostic_id=name, frame_id=30, captured_at=10.5, frame_sha256='a'*64,
                ids=[3], object_names=['cup_01'], weights=[1.], mode='preview',
                context={'context_point_count': 5}, calibration_sha256='b'*64)


def configured_worker(session=None, *, empty=False, all_collision=False, fail=None):
    worker = GraspWorker(session=session)
    calls = []
    objectness = np.array([0, 0, 0, 0, 0] if empty else [1, 0, 1, 1, 1])
    seeds = inputs()['cloud']
    prediction = np.stack([np.r_[score, .03, .02, .02, np.eye(3).ravel(), seeds[index], -1.]
                           for score, index in zip([.1, .9, .4, .7], [0, 2, 3, 4])]).astype(np.float32)
    if empty:
        prediction = np.empty((0, 17), np.float32)

    class Group:
        def __init__(self, rows): self.grasp_group_array = np.array(rows, copy=True)
        def __len__(self): return len(self.grasp_group_array)
        def __getitem__(self, index): return Group(self.grasp_group_array[index])
        def nms(self):
            calls.append('nms')
            if fail == 'nms': raise RuntimeError('test NMS failed')
            return self[[0, 2]]
        def sort_by_score(self):
            calls.append('sort')
            self.grasp_group_array = self.grasp_group_array[np.argsort(-self.grasp_group_array[:, 0])]
            return self

    class Collision:
        def __init__(self, cloud, voxel_size):
            calls.append(('collision_init', np.array(cloud), voxel_size))
        def detect(self, group, **kwargs):
            calls.append(('collision', kwargs))
            return np.ones(len(group), bool) if all_collision else np.arange(len(group)) % 4 == 1

    def load():
        if fail == 'load': raise RuntimeError('test model load failed')
    def net(value):
        calls.append(('forward', value['point_clouds'].numpy().copy()))
        if fail == 'forward': raise RuntimeError('test inference failed')
        return dict(fp2_xyz=Tensor(seeds[None]),
                    objectness_score=Tensor(np.stack([1-objectness, objectness])[None]))
    def decode(value):
        calls.append('decode')
        if fail == 'decode': raise RuntimeError('test decode failed')
        return [Tensor(prediction)]
    worker._load = load
    worker.torch, worker.net, worker.decode = Torch(), net, decode
    worker.group_type, worker.collision_type = Group, Collision
    return worker, calls, prediction


class WorkerDiagnosticsTests(unittest.TestCase):
    def read(self, directory, name='attempt-0001'):
        root = Path(directory)/'grasp-diagnostics'/name
        report = json.loads((root/'inference.json').read_text())
        with np.load(root/'inference.npz', allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in data.files}
        return root, report, arrays

    def test_stages_identify_objectness_collision_nms_and_preserve_output_order(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, calls, decoded = configured_worker(directory)
            metadata, output = worker('detect', payload(), inputs())
            root, report, arrays = self.read(directory)
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(report['counts'], dict(input_points=5, generation_runs=1, sampled_points=20000,
                network_seeds=5, objectness_retained=4, objectness_rejected=1,
                decoded_rows=4, collision_rejected=1, post_collision_rows=3,
                nms_rejected=1, final_rows=2))
            np.testing.assert_array_equal(output['rows'], decoded[[3, 0]])
            np.testing.assert_array_equal(arrays['decoded_rows'], decoded)
            np.testing.assert_array_equal(arrays['decoded_seed_indices'], [0, 2, 3, 4])
            np.testing.assert_array_equal(arrays['final_decoded_indices'], [3, 0])
            np.testing.assert_array_equal(arrays['post_collision_rows'], decoded[[0, 2, 3]])
            np.testing.assert_array_equal(arrays['final_rows'], output['rows'])
            self.assertEqual([row['disposition'] for row in report['decoded_decisions']],
                             ['retained', 'collision', 'nms', 'retained'])
            self.assertTrue(report['decoded_seed_mapping_complete'])
            self.assertTrue(report['nms_mapping']['complete'])
            self.assertEqual(report['frame_id'], 30)
            self.assertEqual(report['captured_at'], 10.5)
            self.assertEqual(report['frame_sha256'], 'a'*64)
            self.assertEqual(metadata['diagnostics']['counts'], report['counts'])
            self.assertEqual(metadata['diagnostics']['report'], 'grasp-diagnostics/attempt-0001/inference.json')
            saved_input = json.loads((root/'input.json').read_text())
            for key, value in payload().items(): self.assertEqual(saved_input[key], value)
            with np.load(root/'input.npz', allow_pickle=False) as saved:
                for key, value in inputs().items(): np.testing.assert_array_equal(saved[key], value)
            self.assertEqual(calls.count('nms'), 1)
            self.assertEqual(calls.count('sort'), 1)

    def test_logging_changes_neither_sample_rng_nor_final_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            logged, logged_calls, _ = configured_worker(directory)
            plain, plain_calls, _ = configured_worker()
            state = np.random.get_state()
            try:
                np.random.seed(17)
                _, first = logged('detect', payload(), inputs())
                next_logged = np.random.random(8)
                np.random.seed(17)
                _, second = plain('detect', payload(), inputs())
                next_plain = np.random.random(8)
            finally:
                np.random.set_state(state)
            np.testing.assert_array_equal(first['rows'], second['rows'])
            np.testing.assert_array_equal(next_logged, next_plain)
            np.testing.assert_array_equal(logged_calls[0][1], plain_calls[0][1])

    def test_each_range_runs_once_and_the_pool_is_filtered_against_every_point(self):
        near = np.array([True, True, False, False, False])
        ranges = np.stack([near, np.ones(5, bool)])
        with tempfile.TemporaryDirectory() as directory:
            worker, calls, decoded = configured_worker(directory)
            _, output = worker('detect', payload(), dict(inputs(), generation_masks=ranges))
            root, report, arrays = self.read(directory)
            forward = [call[1] for call in calls if call[0] == 'forward']
            self.assertEqual(len(forward), 2)
            np.testing.assert_array_equal(np.unique(forward[0][0], axis=0), inputs()['cloud'][near])
            np.testing.assert_array_equal(np.unique(forward[1][0], axis=0), inputs()['cloud'])
            collision = [call[1] for call in calls if call[0] == 'collision_init']
            self.assertEqual(len(collision), 1)
            np.testing.assert_array_equal(collision[0], inputs()['cloud'])
            self.assertEqual(calls.count('nms'), 1)
            np.testing.assert_array_equal(arrays['decoded_rows'], np.concatenate([decoded, decoded]))
            np.testing.assert_array_equal(arrays['decoded_run'], [0]*4+[1]*4)
            np.testing.assert_array_equal(arrays['network_seed_run'], [0]*5+[1]*5)
            np.testing.assert_array_equal(arrays['decoded_seed_indices'], [0, 2, 3, 4, 5, 7, 8, 9])
            self.assertEqual(report['counts'], dict(input_points=5, generation_runs=2, sampled_points=40000,
                network_seeds=10, objectness_retained=8, objectness_rejected=2, decoded_rows=8,
                collision_rejected=2, post_collision_rows=6, nms_rejected=4, final_rows=2))
            self.assertEqual([run['points'] for run in report['generation_runs']], [2, 5])
            self.assertEqual([run['decoded_rows'] for run in report['generation_runs']], [4, 4])
            self.assertEqual([run['post_collision_rows'] for run in report['generation_runs']], [3, 3])
            self.assertEqual(sum(run['final_rows'] for run in report['generation_runs']), len(output['rows']))
            with np.load(root/'input.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['generation_masks'], ranges)

    def test_every_range_must_match_the_cloud_and_contain_points(self):
        for ranges in (np.zeros((1, 5), bool), np.ones((1, 4), bool), np.ones((1, 5)), np.ones(5, bool),
                       np.stack([np.ones(5, bool), np.zeros(5, bool)])):
            worker, calls, _ = configured_worker()
            with self.subTest(ranges=ranges), self.assertRaisesRegex(ValueError, 'every range'):
                worker('detect', payload(), dict(inputs(), generation_masks=ranges))
            self.assertEqual(calls, [])

    def test_empty_objectness_persists_zero_rows_without_collision_or_nms(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, calls, _ = configured_worker(directory, empty=True)
            _, output = worker('detect', payload(), inputs())
            _, report, arrays = self.read(directory)
            self.assertEqual(output['rows'].shape, (0, 17))
            self.assertEqual(report['counts']['objectness_rejected'], 5)
            self.assertEqual(report['counts']['final_rows'], 0)
            self.assertEqual(arrays['decoded_rows'].shape, (0, 17))
            self.assertEqual(arrays['final_decoded_indices'].shape, (0,))
            self.assertEqual(report['stages']['collision'], 'skipped_empty_input')
            self.assertEqual(report['stages']['nms'], 'skipped_empty_input')
            self.assertNotIn('nms', calls)
            self.assertFalse(any(isinstance(c, tuple) and c[0] == 'collision_init' for c in calls))

    def test_all_collisions_persist_individual_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, calls, _ = configured_worker(directory, all_collision=True)
            worker('detect', payload(), inputs())
            _, report, arrays = self.read(directory)
            self.assertEqual(report['counts']['collision_rejected'], 4)
            self.assertEqual(report['counts']['nms_rejected'], 0)
            self.assertEqual(report['counts']['final_rows'], 0)
            self.assertEqual([r['disposition'] for r in report['decoded_decisions']], ['collision']*4)
            self.assertEqual(arrays['final_rows'].shape, (0, 17))
            self.assertEqual(report['stages']['nms'], 'skipped_empty_input')
            self.assertNotIn('nms', calls)

    def test_partial_failures_keep_input_and_completed_stage_arrays(self):
        for fail, expected_stages in [('load', ['sampling']), ('forward', ['sampling']),
                                      ('decode', ['sampling', 'model_forward']),
                                      ('nms', ['sampling', 'model_forward', 'decode', 'collision'])]:
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                worker, _, _ = configured_worker(directory, fail=fail)
                with self.assertRaisesRegex(RuntimeError, 'test'):
                    worker('detect', payload(), inputs())
                root, report, arrays = self.read(directory)
                self.assertTrue((root/'input.npz').is_file())
                self.assertEqual(report['status'], 'failed')
                self.assertEqual(list(report['stages']), expected_stages)
                self.assertIn('RuntimeError', report['error'])
                self.assertIn('sampled_cloud', arrays)
                self.assertNotIn('final_rows', arrays)

    def test_invalid_cloud_keeps_input_and_failed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, _, _ = configured_worker(directory)
            request_arrays = inputs()
            request_arrays['cloud'][0, 2] = -1.
            with self.assertRaisesRegex(ValueError, 'positive Z'):
                worker('detect', payload(), request_arrays)
            root, report, arrays = self.read(directory)
            self.assertEqual(report['status'], 'failed')
            self.assertEqual(arrays, {})
            with np.load(root/'input.npz', allow_pickle=False) as saved:
                self.assertEqual(saved['cloud'][0, 2], -1.)

    def test_diagnostic_identity_prevents_overwrite_and_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, _, _ = configured_worker(directory)
            worker('detect', payload(), inputs())
            path = Path(directory)/'grasp-diagnostics/attempt-0001/inference.json'
            original = path.read_bytes()
            with self.assertRaises(FileExistsError): worker('detect', payload(), inputs())
            self.assertEqual(path.read_bytes(), original)
            for name in ['../outside', 'attempt-0001/../../outside', 'attempt-1', '']:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'diagnostic ID'):
                    worker('detect', payload(name), inputs())
            malformed = payload('attempt-0002')
            malformed['frame_sha256'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'source frame'):
                worker('detect', malformed, inputs())
            self.assertFalse((path.parent.parent/'attempt-0002').exists())


if __name__ == '__main__':
    unittest.main()
