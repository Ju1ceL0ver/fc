# Floor Replacement API

Ready-to-run geometry-first API for floor replacement in room photos.

Pipeline:

1. load a room photo;
2. run Mask2Former semantic segmentation;
3. auto-pick floor and wall labels;
4. estimate a projective floor quadrilateral from the floor mask;
5. tile and warp the replacement floor texture onto that quadrilateral;
6. transfer low-frequency lighting and composite with a soft boundary alpha.

This baseline is intentionally conservative:

- the final mapping is projective;
- the replacement material is treated as a canonical texture sample, not as a perspective photo to stretch directly;
- geometry is kept simple and debuggable.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The repository stores the segmentation checkpoint as LFS shards
(`segmentation_model.pt.part.*` + `segmentation_model.pt.parts.json`).
On the first run the loader assembles `segmentation_model.pt` automatically.

## Single Floor CLI

```bash
source .venv/bin/activate
python -m floor_replace.cli \
  --room rooms/pexels-pexels-user-2157459717-34733780.jpg \
  --floor floors/2.jpeg \
  --output-dir output/run1
```

## Catalog CLI

Render one room against the whole floor catalog:

```bash
source .venv/bin/activate
python -m floor_replace.catalog_cli \
  --room rooms/pexels-pexels-user-2157459717-34733780.jpg \
  --catalog-dir floors \
  --output-dir output/catalog_run
```

## Python API

```python
from floor_replace import FloorReplaceAPI, FloorReplaceAPIConfig

api = FloorReplaceAPI(FloorReplaceAPIConfig(checkpoint_path="segmentation_model.pt"))
result = api.replace_room_from_catalog(
    "rooms/pexels-pexels-user-2157459717-34733780.jpg",
    "floors",
    "output/catalog_run",
)
print(result["manifest_path"])
```

## Inputs

- `--room`: room photo.
- `--floor`: replacement floor material / texture photo.
- `--checkpoint`: Mask2Former checkpoint target path. Defaults to `segmentation_model.pt`.
  If the file is absent but shard files are present, it is assembled automatically.
- `--base-config-id`: HF config used to instantiate the Mask2Former skeleton.
- `--floor-mask`: optional external binary floor mask. If set, segmentation is skipped.
- `--floor-label-id`, `--wall-label-id`: optional explicit semantic class ids.

## Outputs

Each run writes:

- `room_input.jpg`
- `semantic_map.png`
- `floor_mask.png`
- `wall_mask.png`
- `geometry_overlay.jpg`
- `warped_floor.jpg`
- `alpha.png`
- `composite.jpg`
- `metadata.json`

Catalog mode also writes `manifest.json` with all rendered variants.

## Build Bundle

Build a standalone bundle directory and zip archive:

```bash
source .venv/bin/activate
python -m floor_replace.bundle_cli \
  --bundle-dir release/floor_replace_api_bundle \
  --archive-path release/floor_replace_api_bundle.zip
```

The bundle includes:

- `floor_replace/`
- `segmentation_model.pt.parts.json`
- `segmentation_model.pt.part.*`
- `requirements.txt`
- `README.md`
- `tests/`

## Tested Commands

```bash
source .venv/bin/activate
python -m unittest discover -s tests -p 'test_*.py' -v
```

Successful sample runs in this workspace:

- `output/run1`
- `output/run2`
- `output/all_pairs_20260407`

## Current Limitations

- geometry is mask-driven and only lightly regularized;
- there is no true vanishing-point / Manhattan layout optimizer yet;
- lens undistortion is not implemented yet;
- material scale is heuristic;
- lighting transfer only preserves low-frequency shading.

The next production-quality upgrade should be:

- structural line detection;
- vanishing point estimation;
- floor-plane / layout optimization against both the mask and image edges;
- confidence-based fallback to depth / plane models when line geometry is weak.
