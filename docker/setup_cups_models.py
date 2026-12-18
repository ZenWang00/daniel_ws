#!/usr/bin/env python3
"""Install fixed cup-model assets into the local cache; never opens a device."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def verified_download(entry, destination, *, check=False):
    destination = Path(destination)
    if destination.is_file() and digest(destination) == entry['sha256']:
        return
    if check:
        raise ValueError(f'Missing or unverified model: {destination.name}; run station.py setup-cups')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.part')
    for attempt in range(3):
        try:
            if 'google_drive_id' in entry:
                import gdown
                if not gdown.download(id=entry['google_drive_id'], output=str(partial), quiet=False):
                    raise OSError('Public model download did not finish')
            else:
                request = urllib.request.Request(entry['url'], headers={'User-Agent': 'daniel-cups-models/1'})
                with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as output:
                    shutil.copyfileobj(response, output)
            if digest(partial) != entry['sha256']:
                raise ValueError(f'SHA256 mismatch for {destination.name}')
            partial.replace(destination)
            return
        except (OSError, ValueError) as error:
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise ValueError(f'Cannot obtain verified {destination.name}: {error}') from error
            time.sleep(1 + attempt)


def install_sources(manifest, target, names):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for entry in manifest['sources']:
        if entry['name'] not in names:
            continue
        destination = target / entry['name']
        marker = destination / '.daniel-source-revision'
        if marker.is_file() and marker.read_text().strip() == entry['revision']:
            continue
        if destination.exists():
            raise ValueError(f'Unverified source directory already exists: {destination}')
        with tempfile.TemporaryDirectory(dir=target, prefix='.download-') as folder:
            archive = Path(folder) / 'source.zip'
            download = dict(entry, url=f"https://codeload.github.com/{entry['repository']}/zip/{entry['revision']}")
            verified_download(download, archive)
            with zipfile.ZipFile(archive) as source:
                for member in source.infolist():
                    path = Path(member.filename)
                    if path.is_absolute() or '..' in path.parts or (member.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError('Unsafe path in model source archive')
                source.extractall(folder)
            extracted = Path(folder) / (entry['repository'].split('/')[-1] + '-' + entry['revision'])
            extracted.rename(destination)
            marker.write_text(entry['revision'] + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('cups-models.json'))
    parser.add_argument('--directory', type=Path, default=Path(os.environ.get('DANIEL_CUP_MODEL_DIR', '/home/daniel/.cache/cups/models')))
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--sources', nargs='+', choices=('segment-anything', 'dinov2', 'Cutie', 'graspnet-baseline'))
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    if args.sources:
        install_sources(manifest, args.directory, args.sources)
        return 0
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / '.setup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for entry in manifest['models']:
            verified_download(entry, args.directory / entry['name'], check=args.check)
            print('VERIFIED', entry['name'], flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f'cups-models: {exc}', file=sys.stderr)
        raise SystemExit(2)
