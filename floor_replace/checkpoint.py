from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


PARTS_MANIFEST_SUFFIX = ".parts.json"
PARTS_GLOB_SUFFIX = ".part.*"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(checkpoint_path.name + PARTS_MANIFEST_SUFFIX)


def _load_manifest(checkpoint_path: Path) -> Optional[Dict[str, Any]]:
    manifest_path = _manifest_path(checkpoint_path)
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data


def _part_paths(checkpoint_path: Path, manifest: Optional[Dict[str, Any]]) -> List[Path]:
    if manifest and manifest.get("parts"):
        return [checkpoint_path.parent / part_name for part_name in manifest["parts"]]
    return sorted(checkpoint_path.parent.glob(checkpoint_path.name + PARTS_GLOB_SUFFIX))


def _matches_manifest(path: Path, manifest: Optional[Dict[str, Any]]) -> bool:
    if not path.exists():
        return False
    if not manifest:
        return True

    expected_size = manifest.get("size")
    if expected_size is not None and path.stat().st_size != int(expected_size):
        return False

    expected_sha256 = manifest.get("sha256")
    if expected_sha256:
        return _sha256(path) == expected_sha256
    return True


def _assemble_checkpoint(
    checkpoint_path: Path,
    *,
    parts: List[Path],
    manifest: Optional[Dict[str, Any]],
) -> Path:
    missing_parts = [str(part) for part in parts if not part.exists()]
    if missing_parts:
        raise FileNotFoundError(
            "Checkpoint shards are incomplete. Missing: " + ", ".join(missing_parts)
        )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = checkpoint_path.with_name(checkpoint_path.name + ".assembling")
    if temp_path.exists():
        temp_path.unlink()

    with temp_path.open("wb") as destination:
        for part in parts:
            with part.open("rb") as source:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    destination.write(chunk)

    if not _matches_manifest(temp_path, manifest):
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Assembled checkpoint does not match the manifest. "
            "Re-download the LFS shards and try again."
        )

    temp_path.replace(checkpoint_path)
    return checkpoint_path


def resolve_checkpoint_path(checkpoint_path: str | Path) -> Path:
    checkpoint = Path(checkpoint_path)
    manifest = _load_manifest(checkpoint)
    if _matches_manifest(checkpoint, manifest):
        return checkpoint

    parts = _part_paths(checkpoint, manifest)
    if not parts:
        if checkpoint.exists():
            return checkpoint
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Expected either the file itself or shard files "
            f"matching `{checkpoint.name}{PARTS_GLOB_SUFFIX}`."
        )
    return _assemble_checkpoint(checkpoint, parts=parts, manifest=manifest)
