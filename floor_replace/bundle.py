from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable, Optional

from .checkpoint import PARTS_MANIFEST_SUFFIX

DEFAULT_BUNDLE_FILES = (
    "README.md",
    "requirements.txt",
    "segmentation_model.pt",
)


def _expand_bundle_file(root: Path, relative_path: str) -> list[Path]:
    src = root / relative_path
    if src.exists():
        shard_manifest = src.with_name(src.name + PARTS_MANIFEST_SUFFIX)
        if shard_manifest.exists():
            shard_files = sorted(src.parent.glob(src.name + ".part.*"))
            if shard_files:
                return [shard_manifest, *shard_files]
        return [src]

    shard_manifest = src.with_name(src.name + PARTS_MANIFEST_SUFFIX)
    shard_files = sorted(src.parent.glob(src.name + ".part.*"))
    if shard_manifest.exists() and shard_files:
        return [shard_manifest, *shard_files]
    return []


def build_bundle(
    bundle_dir: str,
    *,
    archive_path: Optional[str] = None,
    extra_files: Iterable[str] = (),
) -> dict:
    root = Path.cwd()
    bundle_path = Path(bundle_dir)
    if bundle_path.exists():
        shutil.rmtree(bundle_path)
    bundle_path.mkdir(parents=True, exist_ok=True)

    package_src = root / "floor_replace"
    package_dst = bundle_path / "floor_replace"
    shutil.copytree(package_src, package_dst)

    tests_src = root / "tests"
    if tests_src.exists():
        shutil.copytree(tests_src, bundle_path / "tests")

    copied_files = []
    for relative_path in list(DEFAULT_BUNDLE_FILES) + list(extra_files):
        for src in _expand_bundle_file(root, relative_path):
            dst = bundle_path / src.name
            shutil.copy2(src, dst)
            copied_files.append(str(dst))

    archive_file = None
    if archive_path:
        archive_target = Path(archive_path)
        archive_target.parent.mkdir(parents=True, exist_ok=True)
        if archive_target.suffix == ".zip":
            base_name = archive_target.with_suffix("")
            archive_file = shutil.make_archive(str(base_name), "zip", root_dir=bundle_path.parent, base_dir=bundle_path.name)
        else:
            archive_file = shutil.make_archive(str(archive_target), "zip", root_dir=bundle_path.parent, base_dir=bundle_path.name)

    return {
        "bundle_dir": str(bundle_path),
        "archive_path": archive_file,
        "copied_files": copied_files,
    }
