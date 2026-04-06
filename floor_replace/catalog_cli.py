from __future__ import annotations

import argparse
import json

from .api import FloorReplaceAPI, FloorReplaceAPIConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replace floor for one room against a whole floor catalog.")
    parser.add_argument("--room", required=True, help="Path to the room photo.")
    parser.add_argument("--catalog-dir", required=True, help="Directory with floor textures.")
    parser.add_argument("--output-dir", required=True, help="Directory for the rendered catalog results.")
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
    parser.add_argument("--processor-id", default=None, help="Optional image processor id.")
    parser.add_argument("--floor-label-id", type=int, default=None, help="Explicit floor class id.")
    parser.add_argument("--wall-label-id", type=int, default=None, help="Explicit wall class id.")
    parser.add_argument("--floor-mask", default=None, help="Optional external binary floor mask.")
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
    args = build_parser().parse_args()
    api = FloorReplaceAPI(
        FloorReplaceAPIConfig(
            checkpoint_path=args.checkpoint,
            base_config_id=args.base_config_id,
            processor_id=args.processor_id,
            floor_label_id=args.floor_label_id,
            wall_label_id=args.wall_label_id,
            device=args.device,
            edge_softness=args.edge_softness,
            max_geometry_side=args.max_geometry_side,
            texture_scale=args.texture_scale,
        )
    )
    result = api.replace_room_from_catalog(
        args.room,
        args.catalog_dir,
        args.output_dir,
        floor_mask_path=args.floor_mask,
        texture_scale=args.texture_scale,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
