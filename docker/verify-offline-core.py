#!/usr/bin/env python3
"""Check the local package copy against the runtime's existing pinned revision."""
import hashlib
import json
from pathlib import Path
import sys
import tomllib


def verify(core_dir, runtime_dir, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    expected = manifest["sha256"]
    actual = {"README.md", "pyproject.toml"}
    core_metadata = tomllib.loads((core_dir / "pyproject.toml").read_text())
    readme = core_metadata["project"]["readme"]
    actual.add(readme if isinstance(readme, str) else readme["file"])
    actual.update(
        p.relative_to(core_dir).as_posix()
        for p in (core_dir / "src").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    if actual != set(expected):
        raise ValueError("ssc-core package file set differs from the pinned revision")
    for name, digest in expected.items():
        if hashlib.sha256((core_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"ssc-core differs from its pinned revision: {name}")
    metadata = tomllib.loads((runtime_dir / "pyproject.toml").read_text())
    wanted = "ssc-core @ git+https://github.com/ZenWang00/semantic-shared-control.git@" + manifest["source_commit"]
    if wanted not in metadata["project"]["dependencies"]:
        raise ValueError("ssc-runtime's core revision changed; refresh the verified manifest")
    print("Verified offline core package inputs at " + manifest["source_commit"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: verify-offline-core.py CORE_DIR RUNTIME_DIR MANIFEST")
    verify(*(Path(p) for p in sys.argv[1:]))
