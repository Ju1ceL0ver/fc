# Floor Replacement Warp Research

## Core conclusion

If the target floor is a single planar surface and the camera is reasonably close to a pinhole model, the mathematically correct warp is a **single plane-induced projective transform**. In practice this means:

- use a homography if the floor is flat;
- estimate that homography from reliable geometry, not from a raw mask contour;
- avoid non-projective warps as the primary mapping step if straight grout/plank lines must stay straight.

If lines are "floating" or bending, the usual cause is not `warpPerspective` itself. The usual causes are:

- wrong plane geometry;
- lens distortion left uncorrected;
- using a source floor image that already contains its own perspective;
- using dense flow / TPS / mesh warps without strong geometric constraints;
- weak alpha compositing that leaks onto walls, skirting boards, furniture feet, or shadows.

## What exists in this repo

- `segmentation_model.pt` is a Mask2Former checkpoint.
- `rooms/` contains high-resolution room photos.
- `floors/` contains floor appearance examples / texture photos.

This is enough to build a strong geometry-first pipeline, but segmentation alone is not enough for high-quality perspective preservation. You still need a geometry module.

## The actual geometry problem

There are two separate problems:

1. Estimate the target floor plane in the room image.
2. Parameterize the replacement floor material in a canonical plane coordinate system.

Only after that should you render the material onto the room image.

This distinction matters. If you directly stretch a floor photo into the room mask, you usually mix:

- the perspective already present in the source floor photo;
- the perspective of the destination room;
- local mask noise and boundary errors.

That is exactly how bent lines and unstable plank widths appear.

## Recommended formulation

Represent the new floor in plane coordinates `(u, v)` and render it into the image by inverse mapping:

1. undistort the room image;
2. estimate camera intrinsics / pose or directly estimate a floor homography;
3. for each output pixel inside the floor mask, intersect its camera ray with the floor plane;
4. convert the intersection point to floor UV coordinates;
5. sample the replacement material texture there.

This is equivalent to a homography for a planar floor, but it is easier to control:

- plank/tile orientation;
- material scale;
- seamless tiling;
- mipmapping / anisotropic filtering;
- future extension to multiple floor planes.

## Approaches, from strongest to weakest

### 1. Direct 4-point homography from known floor corners

How it works:

- detect or annotate four floor-plane corners in the room image;
- define a rectangle in canonical floor coordinates;
- compute a homography from canonical plane to image.

Pros:

- exact for a planar floor;
- straight lines stay straight;
- simple and fast;
- easy to implement in OpenCV.

Cons:

- only good if those four points are reliable;
- room photos often do not show all four corners cleanly;
- mask polygons are usually not reliable corner sources by themselves.

When to use:

- manual annotation tool;
- strongly structured scenes with visible corners;
- fallback for QA and dataset creation.

Verdict:

- good baseline;
- not robust enough as the only automatic solution.

### 2. Vanishing points + Manhattan-world room geometry

How it works:

- detect dominant line segments on walls / floor boundaries;
- cluster them into orthogonal directions;
- estimate horizontal vanishing points and optionally the vertical vanishing point;
- recover floor vanishing line / horizon;
- infer the floor plane and room layout under Manhattan assumptions;
- derive the plane-to-image homography.

Pros:

- best balance of geometric correctness and controllability;
- preserves straight lines because the final mapping is still projective;
- stable in indoor scenes where wall-floor seams and wall edges are present;
- gives interpretable confidence metrics.

Cons:

- fails when there are too few clean structural lines;
- weak in cluttered scenes, wide-angle distortion, or heavy furniture occlusion;
- needs careful line filtering and RANSAC.

When to use:

- primary production approach for perspective room photos.

Verdict:

- this should be the main geometry estimator.

### 3. Room-layout estimation network

How it works:

- predict room layout, corners, wall-floor boundaries, and camera alignment from a single image;
- convert the predicted floor polygon / room box into a floor homography.

Pros:

- handles partial occlusion better than pure line geometry;
- can infer hidden corners;
- good complement to segmentation.

Cons:

- layout models usually assume Manhattan interiors;
- requires extra model integration;
- prediction may be semantically plausible but slightly off geometrically.

When to use:

- as a robustifier on top of vanishing-point estimation;
- as fallback when classical line geometry is weak.

Verdict:

- strong secondary module, especially for automatic systems.

### 4. Plane detection from a single RGB image

How it works:

- detect piecewise planar regions and plane parameters directly from RGB;
- choose the floor plane from segmentation + plane confidence;
- render the new material on that plane.

Pros:

- directly solves the "which pixels belong to which plane" problem;
- useful when floor boundary is partially hidden;
- can support multi-plane floors later.

Cons:

- plane predictions are usually lower resolution than the image;
- plane boundaries often still need refinement;
- weaker than explicit room geometry when sharp structural line preservation is the main goal.

When to use:

- robust fallback;
- scenes where mask is good but line cues are weak.

Verdict:

- useful, but I would not make it the only geometry estimator.

### 5. Monocular depth / normals -> fit floor plane

How it works:

- predict dense depth or surface normals;
- restrict to the floor mask;
- robustly fit a plane in that region;
- derive the plane-to-image mapping from the fitted plane.

Pros:

- helps when corners are not visible;
- can generalize to more scene types than a strict layout model;
- good fallback when depth models are strong.

Cons:

- depth is often only relative, not metric;
- high-res consistency is still a problem;
- plane fitting is sensitive to noisy boundaries, rugs, furniture, and glossy floors.

When to use:

- fallback or auxiliary signal;
- confidence fusion with line-based geometry.

Verdict:

- valuable as a support signal, not the first-choice source of truth.

### 6. Dense mesh warp / local projective warps

How it works:

- estimate a dense or grid-based deformation field over the floor;
- use mesh regularization, piecewise homographies, or APAP-like local projective models.

Pros:

- can handle non-planar deviations;
- can absorb residual error after coarse plane estimation;
- useful for stairs, raised platforms, or badly distorted imagery.

Cons:

- this is where straight lines begin to bend if regularization is weak;
- easy to overfit to a noisy mask;
- much harder to debug and QA than a single plane homography.

When to use:

- only as a refinement layer after a projective floor fit;
- only when you explicitly need non-planar support.

Verdict:

- not the main warp for flat floor replacement.

### 7. Generative inpainting / diffusion

How it works:

- ask a generative model to hallucinate a new floor.

Pros:

- visually plausible textures;
- can fake reflections and shadows.

Cons:

- weak geometric guarantees;
- line spacing, perspective, and exact boundaries may drift;
- poor fit for "nothing should float" requirements.

When to use:

- only for optional photometric polish after geometry is locked.

Verdict:

- do not use this as the geometry engine.

## Best production architecture

### Stage 0. Normalize the input

- apply EXIF orientation;
- work at two resolutions:
  - medium resolution for geometry;
  - original or near-original resolution for final rendering;
- undistort before any geometry step whenever possible.

Why this matters:

- a projective transform preserves straight lines only under a pinhole camera model;
- phone wide-angle distortion breaks that assumption.

### Stage 1. Segment the room

Use the existing Mask2Former checkpoint for at least:

- floor;
- walls.

Recommended additions if you can extend labels later:

- ceiling;
- furniture / large occluders;
- rugs;
- windows / mirrors.

Do not use the raw floor mask contour as the floor polygon. Use it as a prior and confidence region.

### Stage 2. Estimate structural geometry

Primary path:

- detect line segments in the image;
- keep structural lines supported by wall / floor boundary evidence;
- estimate Manhattan vanishing points with RANSAC;
- fit a room layout that maximizes:
  - overlap with floor segmentation;
  - alignment with strong edges;
  - orthogonality of Manhattan directions;
  - boundary consistency at wall-floor seams.

Variables worth optimizing:

- focal length `f` if unknown;
- principal point `(cx, cy)` with a weak prior near image center;
- camera rotation `(yaw, pitch, roll)`;
- floor polygon / wall corner positions in room coordinates.

Output:

- floor plane homography `H_floor`;
- confidence score;
- optional room axes in plane coordinates.

### Stage 3. Fallback geometry if the primary path is weak

Fallback A:

- run a room-layout model and use its floor polygon / corners.

Fallback B:

- run plane detection or depth estimation;
- fit a floor plane inside the floor mask;
- enforce consistency with any available vanishing-point evidence.

Confidence fusion should prefer:

- line-based geometry when structural lines are strong;
- learned layout / plane cues when the room is cluttered.

### Stage 4. Canonicalize the replacement floor material

This is critical and often overlooked.

The floor image in `floors/` should ideally be treated as a **material sample**, not as a complete perspective image to stretch directly into the room.

Recommended preprocessing:

- crop a clean central texture region;
- if the source floor photo has perspective, rectify it to a fronto-parallel tile first;
- create a seamless tile or at least a large repeatable patch;
- build a texture pyramid for minification.

If the material has strong directional structure:

- estimate dominant plank / grout direction;
- allow alignment with the room's principal floor axis.

### Stage 5. Render with inverse mapping

For each pixel `p` on the target floor:

- back-project `p` through camera intrinsics;
- intersect the ray with the estimated floor plane;
- convert the intersection to floor UV coordinates;
- sample the canonical material texture;
- composite only inside the refined floor mask.

Implementation details that matter:

- use inverse mapping, not forward splatting;
- use mipmaps or anisotropic filtering;
- avoid nearest-neighbor and naive bilinear minification on detailed floor textures;
- clamp or regularize UV scale to avoid implausibly tiny or huge planks.

### Stage 6. Preserve real lighting cues

Perspective correctness alone is not enough. The result also fails if the new floor ignores scene lighting.

Recommended:

- estimate low-frequency shading from the original floor region;
- multiply the rendered material by that shading field;
- preserve contact shadows near walls and furniture feet;
- optionally preserve a weak high-frequency illumination residual if the original floor is matte enough.

Do not let lighting transfer corrupt the new material with the old floor texture pattern. Keep only illumination, not reflectance.

### Stage 7. Boundary refinement

Use edge-aware refinement around:

- skirting boards;
- wall-floor seams;
- chair and table legs;
- rug boundaries.

Typical fixes:

- soft matte on the boundary;
- guided filtering;
- separate occluder mask;
- thin shadow retention band near walls.

## What I would explicitly avoid

- warping the source floor photo directly to the destination mask without canonicalizing it;
- using the floor mask polygon itself as the homography quadrilateral;
- using TPS / optical flow / unconstrained mesh warps as the default;
- skipping undistortion for phone photos;
- rendering at low resolution and then upscaling;
- using generative models to "fix" geometry errors after the fact.

## Why homography is still the correct final warp

For a planar floor under perspective projection:

- world lines on the floor map to image lines;
- a plane-to-image mapping is projective;
- therefore a correct homography preserves straight grout/plank lines.

If you see curved seams after replacement, one of these is true:

- the camera image was still distorted;
- the floor is not actually modeled as one plane;
- the source texture already contains perspective;
- the applied warp is not a single projective mapping.

## Practical system recommendation

If the goal is a production system with high geometric quality, I would implement this exact order:

1. Undistort room image if camera parameters are known; otherwise estimate mild radial correction from straight lines when possible.
2. Run Mask2Former segmentation to get floor and walls.
3. Detect structural lines and estimate Manhattan vanishing points.
4. Optimize a room/floor layout against:
   - floor mask overlap,
   - wall-floor edge alignment,
   - vanishing-point consistency.
5. Produce a single floor homography and confidence score.
6. If confidence is low, fall back to layout network or plane/depth fitting.
7. Convert source floor image into a canonical repeatable texture.
8. Render by inverse mapping from image pixels to floor UV coordinates.
9. Transfer low-frequency shading and refine boundaries.
10. Reject or flag cases where structural consistency checks fail.

## Suggested confidence checks

Before accepting a result, measure:

- vanishing-point reprojection error of dominant room lines;
- distance between projected wall-floor boundaries and real edges;
- consistency between rendered synthetic floor line directions and estimated vanishing points;
- mask leakage onto walls or furniture;
- local floor scale smoothness in UV space.

Good automatic rejection rules are often more valuable than another fancy warp.

## Decision table

| Method | Straight-line preservation | Robustness | Complexity | Use as primary? |
| --- | --- | --- | --- | --- |
| 4-point homography | Excellent if corners are right | Medium | Low | Only baseline / manual |
| VP + Manhattan layout | Excellent | High in indoor rooms | Medium | Yes |
| Layout network | Good to excellent | Medium to high | Medium / high | Secondary / fallback |
| PlaneRCNN-style plane fit | Good | Medium | High | Fallback |
| Depth + plane fitting | Good | Medium | Medium / high | Auxiliary / fallback |
| Mesh / APAP / local warp | Variable | Medium | High | Only refinement |
| Diffusion / inpainting | Poor guarantees | Visually flexible | High | No |

## Final recommendation

For this project, the correct design is:

- **geometry-first**;
- **single projective floor warp as the main renderer**;
- **room-layout / vanishing-point estimation as the primary geometry module**;
- **depth / plane models as fallbacks, not as the main truth source**;
- **material canonicalization before rendering**.

If you do just one thing right, do this:

- never solve the problem as "take room mask and bend floor image into it";
- solve it as "estimate the floor plane and render a canonical floor texture onto that plane".

That is the boundary between a toy demo and a system where lines stay stable.

## Sources

- OpenCV homography tutorial: https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html
- OpenCV camera calibration / undistortion tutorial: https://docs.opencv.org/3.4/d4/d94/tutorial_camera_calibration.html
- Criminisi, Reid, Zisserman, "Single View Metrology": https://www.robots.ox.ac.uk/~vgg/publications/1999/Criminisi99/criminisi99.pdf
- Zou et al., "LayoutNet: Reconstructing the 3D Room Layout From a Single RGB Image": https://openaccess.thecvf.com/content_cvpr_2018/html/Zou_LayoutNet_Reconstructing_the_CVPR_2018_paper.html
- Liu et al., "PlaneRCNN: 3D Plane Detection and Reconstruction From a Single Image": https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_PlaneRCNN_3D_Plane_Detection_and_Reconstruction_From_a_Single_Image_CVPR_2019_paper.html
- Cheng et al., "Mask2Former": https://openaccess.thecvf.com/content/CVPR2022/html/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.html
- Yang et al., "Depth Anything V2": https://arxiv.org/abs/2406.09414
- Li et al., "PatchFusion: An End-to-End Tile-Based Framework for High-Resolution Monocular Metric Depth Estimation": https://openaccess.thecvf.com/content/CVPR2024/html/Li_PatchFusion_An_End-to-End_Tile-Based_Framework_for_High-Resolution_Monocular_Metric_Depth_CVPR_2024_paper.html
- Zaragoza et al., "As-Projective-As-Possible Image Stitching": https://cs.adelaide.edu.au/~tjchin/apap/files/tpami_mdlt_lowres.pdf
