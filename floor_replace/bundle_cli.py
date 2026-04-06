from __future__ import annotations

import argparse
import json

from .bundle import build_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a standalone floor replacement API bundle.")
    parser.add_argument("--bundle-dir", required=True, help="Target directory for the bundle.")
    parser.add_argument("--archive-path", default=None, help="Optional zip archive path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = build_bundle(args.bundle_dir, archive_path=args.archive_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
