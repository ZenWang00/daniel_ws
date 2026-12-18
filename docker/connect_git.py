#!/usr/bin/env python3
"""Connect an existing station folder to the public deployment repository once."""
from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys

DEFAULT_WORKSPACE = Path('/home/marcomaccarini/shared/daniel_ws')
DEFAULT_REMOTE = 'https://github.com/ZenWang00/daniel_ws.git'
BACKUP_NAME = 'daniel-connect-backup'


def git(root: Path, *args: str, check: bool = True, visible: bool = False):
    result = subprocess.run(['git', '-C', str(root), *args],
                            capture_output=not visible)
    if check and result.returncode:
        detail = (result.stderr or b'').decode(errors='replace').strip()
        raise RuntimeError(detail or f'git {args[0]} failed ({result.returncode})')
    return result


def git_text(root: Path, *args: str) -> str:
    return git(root, *args).stdout.decode().strip()


def same_remote(first: str, second: str) -> bool:
    return first.rstrip('/').removesuffix('.git') == second.rstrip('/').removesuffix('.git')


def check_incoming_files(root: Path, revision: str) -> None:
    """Protect station-only files and refuse directory/symlink collisions."""
    names = set()
    for record in git(root, 'ls-tree', '-r', '-z', revision).stdout.split(b'\0'):
        if not record:
            continue
        header, raw_name = record.split(b'\t', 1)
        mode = header.split()[0]
        name = os.fsdecode(raw_name)
        path = PurePosixPath(name)
        names.add(name)
        private_env = path.name.startswith('.env') and not path.name.endswith(('.example', '.template'))
        protected = path.parts[0] in ('tmp', 'log', 'output', '.git') or name.startswith('camera_calibration/baselines/')
        if private_env or protected or mode not in (b'100644', b'100755'):
            raise RuntimeError(f'Remote contains a station-only or unsupported path: {name}')
        destination = root / name
        if destination.is_dir():
            raise RuntimeError(f'A local directory would be replaced by a file: {name}')
        if any(p.is_symlink() for p in (destination, *destination.parents) if p != root and root in p.parents):
            raise RuntimeError(f'A local symlink conflicts with an incoming file: {name}')
    if not {'compose.yaml', 'docker/station.py'} <= names:
        raise RuntimeError('The remote main branch is not a complete station deployment checkout.')


def save_git_metadata(git_dir: Path) -> Path:
    backup = git_dir / BACKUP_NAME
    backup.mkdir(mode=0o700)  # Never overwrite a previous connection backup.
    metadata = backup / 'git-before-connect'
    metadata.mkdir(mode=0o700)
    for item in git_dir.iterdir():
        if item == backup:
            continue
        destination = metadata / item.name
        if item.is_dir() and not item.is_symlink():
            shutil.copytree(item, destination, symlinks=True)
        else:
            shutil.copy2(item, destination, follow_symlinks=False)
    return backup


def connect(workspace: Path, remote: str) -> None:
    root = workspace.expanduser().resolve()
    if not shutil.which('git'):
        raise RuntimeError('Git is not installed or is not on PATH.')
    root.mkdir(parents=True, exist_ok=True)
    git_dir = root / '.git'
    if git_dir.exists() or git_dir.is_symlink():
        if not git_dir.is_dir() or git_dir.is_symlink():
            raise RuntimeError('This helper requires a normal .git directory, not a linked worktree.')
        if Path(git_text(root, 'rev-parse', '--show-toplevel')).resolve() != root:
            raise RuntimeError('The workspace is not the root of its own Git repository.')
    else:
        git(root, 'init', '--initial-branch=main')

    remotes = git_text(root, 'remote').splitlines()
    if any(name != 'origin' for name in remotes):
        raise RuntimeError('Existing additional Git remotes found; they were left unchanged.')
    origin = git_text(root, 'remote', 'get-url', 'origin') if 'origin' in remotes else None
    if origin and not same_remote(origin, remote):
        raise RuntimeError(f'Existing origin points elsewhere ({origin}); it was left unchanged.')

    if git(root, 'rev-parse', '--verify', 'HEAD', check=False).returncode == 0:
        branch = git_text(root, 'branch', '--show-current')
        upstream = git(root, 'rev-parse', '--abbrev-ref', '@{upstream}', check=False)
        if origin and branch == 'main' and upstream.returncode == 0 and upstream.stdout.strip() == b'origin/main':
            print(f'Already connected: {root}\nRun git pull --ff-only, then python3 docker/station.py build.')
            return
        raise RuntimeError('Existing commits found. This one-time helper only adopts a folder with no commits; existing history was left unchanged.')

    if (git_dir / BACKUP_NAME).exists():
        raise RuntimeError(f'A previous backup exists at {git_dir / BACKUP_NAME}; it was not overwritten.')
    if not origin:
        git(root, 'remote', 'add', 'origin', remote)
    print(f'Fetching the public deployment into {root} ...', flush=True)
    git(root, 'fetch', '--no-tags', 'origin', 'refs/heads/main:refs/remotes/origin/main', visible=True)
    revision = git_text(root, 'rev-parse', 'refs/remotes/origin/main^{commit}')
    check_incoming_files(root, revision)

    # Fetch leaves local files/index untouched. Preserve the existing index and
    # Git metadata before replacing them with the published branch's index.
    backup = save_git_metadata(git_dir)
    git(root, 'reset', '--mixed', revision)
    git(root, 'branch', '-M', 'main')
    patch = backup / 'working-tree.patch'
    patch.write_bytes(git(root, 'diff', '--binary', '--no-ext-diff', '--no-textconv').stdout)
    patch.chmod(0o600)
    git(root, 'restore', '--worktree', '--', '.')
    git(root, 'branch', '--set-upstream-to=origin/main', 'main')
    print(f'Connected: {root}\nPrevious Git metadata and source differences: {backup}')
    print('Local .env files, experiment data, caches and other untracked files were preserved.')
    print('Next: python3 docker/station.py build\nFuture updates: git pull --ff-only')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument('--remote', default=DEFAULT_REMOTE)
    args = parser.parse_args(argv)
    try:
        connect(args.workspace, args.remote)
    except (OSError, RuntimeError) as exc:
        print(f'daniel-connect: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
