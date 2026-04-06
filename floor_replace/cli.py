from __future__ import annotations

import argparse
import json

from .pipeline import PipelineConfig, run_pipeline
from .runtime import install_runtime_warning_filters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Baseline floor replacement pipeline.")
    parser.add_argument("--room", required=True, help="Path to the room photo.")
    parser.add_argument("--floor", required=True, help="Path to the replacement floor texture.")
    parser.add_argument("--output-dir", required=True, help="Directory for outputs.")
    parser.add_argument(
        "--checkpoint",
        default="segmentation_model.pt",
        help="Path to the Mask2Former checkpoint.",
    )
    parser.add_argument(
        "--base-config-id",
        default="facebook/mask2former-swin-base-ade-semantic",
        help="Hugging Face config id used to instantiate the Mask2Former skeleton.",
    )
    parser.add_argument(
        "--processor-id",
        default=None,
        help="Optional image processor id. Defaults to `--base-config-id`.",
    )
    parser.add_argument("--floor-label-id", type=int, default=None, help="Explicit floor class id.")
    parser.add_argument("--wall-label-id", type=int, default=None, help="Explicit wall class id.")
    parser.add_argument(
        "--floor-mask",
        default=None,
        help="Optional external binary floor mask. If set, segmentation is skipped.",
    )
    parser.add_argument("--device", default="auto", help="`auto`, `cpu`, `cuda`, or `mps`.")
    parser.add_argument("--texture-scale", type=float, default=1.0, help="Material tiling scale.")
    parser.add_argument("--edge-softness", type=float, default=7.0, help="Alpha feather size in pixels.")
    parser.add_argument(
        "--max-geometry-side",
        type=int,
        default=1600,
        help="Max side length used during geometry estimation.",
    )
    return parser


def main() -> None:
    install_runtime_warning_filters()
    args = build_parser().parse_args()
    config = PipelineConfig(
        room_path=args.room,
        floor_texture_path=args.floor,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        base_config_id=args.base_config_id,
        processor_id=args.processor_id,
        floor_label_id=args.floor_label_id,
        wall_label_id=args.wall_label_id,
        floor_mask_path=args.floor_mask,
        device=args.device,
        texture_scale=args.texture_scale,
        edge_softness=args.edge_softness,
        max_geometry_side=args.max_geometry_side,
    )
    result = run_pipeline(config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
