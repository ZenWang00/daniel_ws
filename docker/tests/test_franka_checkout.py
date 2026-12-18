import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'build-franka.sh'


class FrankaCheckoutTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.remote = self.root / 'remotes/libfranka.git'
        self.remote.mkdir(parents=True)
        self.git(self.remote, 'init', '-b', 'main')
        self.git(self.remote, 'config', 'user.name', 'Fixture')
        self.git(self.remote, 'config', 'user.email', 'fixture@example.invalid')
        (self.remote / 'source.txt').write_text('release\n')
        self.git(self.remote, 'add', 'source.txt')
        self.git(self.remote, 'commit', '-m', 'Release')
        self.revision = self.git(self.remote, 'rev-parse', 'HEAD')
        self.git(self.remote, 'tag', '-a', '0.20.5', '-m', 'Release 0.20.5')
        (self.remote / 'source.txt').write_text('later release\n')
        self.git(self.remote, 'commit', '-am', 'Later release')
        self.git(self.remote, 'tag', 'unrelated')
        self.target = self.root / 'checkout'

    def git(self, root, *args):
        return subprocess.run(['git', '-C', str(root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    def checkout(self, tag):
        # Execute the production checkout function against a real local remote.
        # The URL rewrite keeps this test independent of network availability.
        script = SCRIPT.read_text().split('cd /opt/daniel/franka_ws\n', 1)[0]
        env = dict(os.environ)
        env.update(
            FRANKA_ROS2_REV=self.revision, LIBFRANKA_REV=self.revision,
            FRANKA_DESCRIPTION_REV=self.revision, LIBFRANKA_TAG=tag,
            GIT_CONFIG_COUNT='1',
            GIT_CONFIG_KEY_0=f'url.{(self.root / "remotes").as_uri()}/.insteadOf',
            GIT_CONFIG_VALUE_0='https://github.com/frankarobotics/',
        )
        return subprocess.run(
            ['bash', '-c', script + '\ncheckout libfranka "$LIBFRANKA_REV" "$1" "$LIBFRANKA_TAG"\n',
             'checkout-test', str(self.target)],
            env=env, capture_output=True, text=True,
        )

    def test_release_tag_is_available_in_shallow_pinned_checkout(self):
        result = self.checkout('0.20.5')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.git(self.target, 'rev-parse', 'HEAD'), self.revision)
        self.assertEqual(self.git(self.target, 'rev-parse', '--is-shallow-repository'), 'true')
        self.assertEqual(self.git(self.target, 'describe', '--tags'), '0.20.5')
        self.assertEqual(self.git(self.target, 'tag', '--list'), '0.20.5')

    def test_mismatched_release_tag_fails_without_changing_pinned_head(self):
        result = self.checkout('unrelated')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('does not match pinned commit', result.stderr)
        self.assertEqual(self.git(self.target, 'rev-parse', 'HEAD'), self.revision)


if __name__ == '__main__':
    unittest.main()
