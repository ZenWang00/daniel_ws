#!/usr/bin/env python3
"""Build the fixed GraspNet inference stack for the image's PyTorch/CUDA ABI.

Only compatibility and packaging are patched. Network, sampling, collision,
NMS and candidate ordering remain in the upstream implementation.
"""
import ast
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import tarfile
import tempfile

from setup_cups_models import digest, install_sources, verified_download


def patch_detector(root):
    patches = []
    for path in sorted(root.rglob('*')):
        if path.suffix not in ('.cpp', '.cu', '.h'):
            continue
        original = path.read_text()
        updated = original.replace('.type().is_cuda()', '.is_cuda()').replace('.data<', '.data_ptr<')
        if updated != original:
            path.write_text(updated)
            patches.append(str(path.relative_to(root)))
    dataset = root / 'dataset/graspnet_dataset.py'
    text = dataset.read_text()
    old = 'from torch._six import container_abcs'
    if old not in text:
        raise ValueError('Unexpected pinned GraspNet dataset import')
    dataset.write_text(text.replace(old, 'import collections.abc as container_abcs'))
    knn = root / 'knn/setup.py'
    text = knn.read_text()
    old = 'if torch.cuda.is_available() and CUDA_HOME is not None:'
    if old not in text:
        raise ValueError('Unexpected pinned GraspNet KNN build configuration')
    # Docker builds have a CUDA toolkit, but no attached GPU. Build CUDA anyway.
    knn.write_text(text.replace(old, 'if CUDA_HOME is not None:'))
    return patches + ['dataset/graspnet_dataset.py', 'knn/setup.py']


def patch_api(root):
    # Evaluation modules drag obsolete dataset dependencies into inference.
    # Keep the exact original grasp implementation and compiled NMS.
    (root / 'graspnetAPI/__init__.py').write_text(
        'from .grasp import Grasp, GraspGroup, RectGrasp, RectGraspGroup\n')
    setup = root / 'setup.py'
    original = setup.read_text()
    tree = ast.parse(original)
    keyword = next(k for n in ast.walk(tree) if isinstance(n, ast.Call)
                   for k in n.keywords if k.arg == 'install_requires')
    lines = original.splitlines(keepends=True)
    before = ''.join(lines[:keyword.value.lineno - 1]) + lines[keyword.value.lineno - 1][:keyword.value.col_offset]
    after = lines[keyword.value.end_lineno - 1][keyword.value.end_col_offset:] + ''.join(lines[keyword.value.end_lineno:])
    dependencies = ['numpy==1.26.4', 'scipy', 'transforms3d==0.4.2', 'open3d==0.19.0',
                    'Pillow', 'opencv-python-headless', 'grasp-nms==1.0.2']
    setup.write_text(before + repr(dependencies) + after)


def main():
    manifest_path = Path('/opt/daniel/cups-models.json')
    manifest = json.loads(manifest_path.read_text())
    source_root = Path(os.environ.get('DANIEL_CUP_SOURCE_DIR', '/opt/daniel/cup-sources'))
    install_sources(manifest, source_root, ['graspnet-baseline'])
    detector = source_root / 'graspnet-baseline'
    patches = patch_detector(detector)
    env = os.environ.copy()
    env.setdefault('MAX_JOBS', '4')
    for directory in ('pointnet2', 'knn'):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                        '--no-build-isolation', '.'], cwd=detector / directory, env=env, check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                    '--no-build-isolation', 'grasp-nms==1.0.2'], check=True)
    with tempfile.TemporaryDirectory(prefix='grasp-api-') as folder:
        archive = Path(folder) / 'api.tar.gz'
        verified_download(manifest['graspnet_api'], archive)
        with tarfile.open(archive) as bundle:
            bundle.extractall(folder, filter='data')
        api = Path(folder) / 'graspnetAPI-1.2.11'
        patch_api(api)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                        '--no-build-isolation', str(api)], check=True)
    paths = [detector, *(detector / p for p in ('models', 'utils', 'pointnet2', 'knn'))]
    Path(site.getsitepackages()[0], 'daniel-grasp-sources.pth').write_text(
        ''.join(str(p) + '\n' for p in paths))
    record = dict(source_manifest_sha256=digest(manifest_path), compatibility_patches=patches,
                  api_patch='Inference exports/dependencies only; grasp.py and NMS unchanged',
                  cuda_arch=os.environ['TORCH_CUDA_ARCH_LIST'])
    Path('/opt/daniel/manifests').mkdir(parents=True, exist_ok=True)
    Path('/opt/daniel/manifests/grasp-build.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
