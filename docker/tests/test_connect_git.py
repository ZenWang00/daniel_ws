import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('connect_git', Path(__file__).resolve().parents[1] / 'connect_git.py')
connector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(connector)


class ConnectGitTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.remote = self.root / 'remote'
        self.remote.mkdir()
        self.run_git(self.remote, 'init', '-b', 'main')
        self.run_git(self.remote, 'config', 'user.name', 'Fixture')
        self.run_git(self.remote, 'config', 'user.email', 'fixture@example.invalid')
        (self.remote / 'docker').mkdir()
        (self.remote / 'docker/station.py').write_text('new launcher\n')
        (self.remote / 'compose.yaml').write_text('services: {}\n')
        (self.remote / '.gitignore').write_text('tmp/\n.env\n.env.*\n!.env.example\ncamera_calibration/baselines/\n')
        self.run_git(self.remote, 'add', '.')
        self.run_git(self.remote, 'commit', '-m', 'Initial deployment')

    def run_git(self, root, *args):
        return subprocess.run(['git', '-C', str(root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    def invoke(self, station):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = connector.main(['--workspace', str(station), '--remote', str(self.remote)])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_adopts_existing_unborn_folder_preserving_local_files_and_index(self):
        station = self.root / 'station'
        (station / 'docker').mkdir(parents=True)
        (station / 'docker/station.py').write_text('old launcher\n')
        (station / 'docker/.env').write_text('ROBOT_IP=private\n')
        (station / 'tmp').mkdir()
        (station / 'tmp/capture.json').write_text('experiment\n')
        baseline = station / 'camera_calibration/baselines/session/calibration.json'
        baseline.parent.mkdir(parents=True)
        baseline.write_text('local calibration\n')
        (station / 'personal.txt').write_text('local note\n')
        self.run_git(station, 'init', '-b', 'master')
        self.run_git(station, 'add', 'personal.txt')
        original_index = (station / '.git/index').read_bytes()
        code, _, error = self.invoke(station)
        self.assertEqual(code, 0, error)
        self.assertEqual((station / 'docker/station.py').read_text(), 'new launcher\n')
        self.assertEqual((station / 'docker/.env').read_text(), 'ROBOT_IP=private\n')
        self.assertEqual((station / 'tmp/capture.json').read_text(), 'experiment\n')
        self.assertEqual(baseline.read_text(), 'local calibration\n')
        self.assertEqual((station / 'personal.txt').read_text(), 'local note\n')
        backup = station / '.git' / connector.BACKUP_NAME
        self.assertEqual((backup / 'git-before-connect/index').read_bytes(), original_index)
        self.assertIn('old launcher', (backup / 'working-tree.patch').read_text())
        self.assertEqual(self.run_git(station, 'branch', '--show-current'), 'main')
        self.assertEqual(self.run_git(station, 'rev-parse', '--abbrev-ref', '@{upstream}'), 'origin/main')
        self.assertEqual(self.run_git(station, 'diff', '--name-only'), '')
        self.run_git(station, 'pull', '--ff-only')
        self.assertEqual(self.invoke(station)[0], 0)  # A rerun never overwrites the backup.
        self.run_git(station, 'apply', str(backup / 'working-tree.patch'))
        self.assertEqual((station / 'docker/station.py').read_text(), 'old launcher\n')

    def test_creates_missing_workspace(self):
        station = self.root / 'missing/child'
        code, _, error = self.invoke(station)
        self.assertEqual(code, 0, error)
        self.assertTrue((station / 'compose.yaml').is_file())
        self.assertEqual(self.run_git(station, 'branch', '--show-current'), 'main')

    def test_refuses_other_origin_without_changing_it(self):
        station = self.root / 'station'
        station.mkdir()
        self.run_git(station, 'init', '-b', 'main')
        self.run_git(station, 'remote', 'add', 'origin', str(self.root / 'other'))
        code, _, error = self.invoke(station)
        self.assertEqual(code, 2)
        self.assertIn('points elsewhere', error)
        self.assertEqual(self.run_git(station, 'remote', 'get-url', 'origin'), str(self.root / 'other'))
        self.assertFalse((station / '.git' / connector.BACKUP_NAME).exists())

    def test_refuses_existing_local_commits(self):
        station = self.root / 'station'
        station.mkdir()
        self.run_git(station, 'init', '-b', 'main')
        self.run_git(station, 'config', 'user.name', 'Fixture')
        self.run_git(station, 'config', 'user.email', 'fixture@example.invalid')
        (station / 'local.txt').write_text('local\n')
        self.run_git(station, 'add', '.')
        self.run_git(station, 'commit', '-m', 'Local history')
        before = self.run_git(station, 'rev-parse', 'HEAD')
        code, _, error = self.invoke(station)
        self.assertEqual(code, 2)
        self.assertIn('Existing commits', error)
        self.assertEqual(self.run_git(station, 'rev-parse', 'HEAD'), before)
        self.assertEqual(self.run_git(station, 'remote'), '')

    def test_refuses_remote_that_would_overwrite_private_configuration(self):
        (self.remote / 'docker/.env').write_text('published config\n')
        self.run_git(self.remote, 'add', '-f', 'docker/.env')
        self.run_git(self.remote, 'commit', '-m', 'Bad fixture')
        station = self.root / 'station'
        (station / 'docker').mkdir(parents=True)
        local = station / 'docker/.env'
        local.write_text('keep this\n')
        code, _, error = self.invoke(station)
        self.assertEqual(code, 2)
        self.assertIn('station-only', error)
        self.assertEqual(local.read_text(), 'keep this\n')
        self.assertFalse((station / '.git' / connector.BACKUP_NAME).exists())


if __name__ == '__main__':
    unittest.main()
