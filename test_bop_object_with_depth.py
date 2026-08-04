#!/usr/bin/env python3
"""Variant of test_bop_object.py that feeds SAM 3D Objects our own real BOP
ground-truth depth (backprojected into a pointmap) instead of letting it
estimate one internally via MoGe.

VALIDATED against 4 real BOP references (tudl dragon, lmo eggbox, lmo glue,
ycbv bowl; see the conversation this was written in for the concrete
numbers): on an object MoGe already reconstructs well (the dragon), this
gives an equally-good result. On textureless/symmetric/concave objects where
MoGe's monocular depth estimate is unreliable (eggbox, glue, bowl), MoGe's
estimated camera distance was off by 32-96%; feeding real depth brought that
down to <2% in all three cases. Net conclusion: prefer this over
test_bop_object.py's MoGe-only path whenever real BOP depth is available
(which it always is for BOP references) -- see generate_all_references_depth.py
for the batch version of this.

What's confirmed by reading the source (not guessed):
  - Shape: pointmap must be (H, W, 3), matching a per-pixel point grid aligned
    with the input image -- confirmed via the `loaded_image.shape !=
    points_tensor.shape` check and the subsequent interpolate() call in
    `compute_pointmap`, which also means we do NOT need to pre-resize our
    pointmap to SAM3D's internal resolution; it interpolates automatically.
  - When you supply your own pointmap, `intrinsics` is set to None and the
    pipeline infers intrinsics FROM the pointmap geometry itself -- it does
    NOT take an explicit intrinsics override, so there's no direct way to
    hand it the real BOP cam_K even though we have it.
  - The internal-MoGe path applies `camera_to_pytorch3d_camera()` (a fixed
    rotation, see inference_pipeline_pointmap.py's `camera_to_pytorch3d_camera`)
    to MoGe's raw "R3 camera space" points before using them. When you supply
    your own pointmap, this transform is SKIPPED -- the code assumes whatever
    you pass in is ALREADY in that same target frame. This script applies that
    exact transform (imported from the real module, not reimplemented) to our
    BOP-depth backprojection, on the assumption that "R3 camera space" means
    the same thing as BOP's own camera convention (X-right, Y-down, Z-forward,
    i.e. standard OpenCV/pinhole) -- CONFIRMED by the 4-reference validation
    above (a wrong frame assumption would have produced visibly distorted
    geometry and/or wildly wrong translation, not the close numeric agreement
    observed).
  - Whether background/masked-out pixels in the pointmap need to be zeroed,
    NaN'd, or left as raw backprojected values: CONFIRMED they must be marked
    invalid (`inf`, see `backproject_full_image`'s docstring) -- leaving them
    as the naive (0,0,0) that depth=0 produces crashes SAM3D's internal
    intrinsics-recovery step (scipy least_squares on degenerate duplicate
    points).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

UNOPOSE_ROOT = Path("/media/nvidia/F/cherry/UNOPose")
DEFAULT_OUT_ROOT = Path("/media/nvidia/F/cherry/sam3d_test_outputs_depth")

if str(UNOPOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(UNOPOSE_ROOT))
sys.path.append("notebook")

from scripts.synth_ref_pipeline import bop_io  # noqa: E402


def backproject_full_image(depth_m, K):
    """Standard pinhole backprojection over the FULL image grid (not cropped
    to the object bbox -- SAM3D's pointmap, like its RGB input, is expected to
    cover the whole frame, matching what MoGe would produce for the same
    image). Returns (H, W, 3) in BOP/OpenCV camera convention (X-right,
    Y-down, Z-forward), same convention `bop_io`/`geometry.py` use elsewhere
    in this project.

    Pixels with depth<=0 (no valid BOP depth reading -- background, or
    sensor holes) are set to `inf`, NOT left as the naive (0,0,0) that
    depth=0 would otherwise produce. This matches the convention
    `infer_intrinsics_from_pointmap` (in sam3d_objects/pipeline/utils/pointmap.py)
    already expects: it never receives an explicit mask for the
    user-supplied-pointmap path, but it DOES always compute
    `finite_mask = torch.isfinite(points).all(dim=-1)` and ANDs it into the
    mask used for `recover_focal_shift`'s optimization. Confirmed empirically:
    leaving background as (0,0,0) fed a cluster of degenerate duplicate points
    into that least-squares solve and crashed it with "Residuals are not
    finite in the initial point" (scipy least_squares, called from
    moge.utils.geometry_numpy.solve_optimal_focal_shift) -- the fix is to make
    those pixels explicitly invalid so `finite_mask` excludes them instead.
    """
    import numpy as np
    H, W = depth_m.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xs, ys = np.meshgrid(np.arange(W) - cx, np.arange(H) - cy)
    valid = depth_m > 0
    X = np.where(valid, xs * depth_m / fx, np.inf)
    Y = np.where(valid, ys * depth_m / fy, np.inf)
    Z = np.where(valid, depth_m, np.inf)
    return np.stack([X, Y, Z], axis=-1).astype(np.float32)  # (H, W, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-dir", default=str(UNOPOSE_ROOT / "datasets" / "BOP_DATASETS"))
    parser.add_argument("--ref-scene-id", type=int, required=True)
    parser.add_argument("--ref-im-id", type=int, required=True)
    parser.add_argument("--obj-id", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="hf")
    parser.add_argument("--num-frames", type=int, default=60)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        DEFAULT_OUT_ROOT / f"{args.dataset}_{args.ref_scene_id}_{args.ref_im_id}_{args.obj_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    ref_record = bop_io.load_reference_record(data_dir, args.dataset, args.ref_scene_id, args.ref_im_id, args.obj_id)
    if ref_record is None:
        raise SystemExit(f"reference not found: dataset={args.dataset} ref_scene_id={args.ref_scene_id} "
                          f"ref_im_id={args.ref_im_id} obj_id={args.obj_id}")

    depth_m = bop_io.load_depth_meters(ref_record.scene_folder, ref_record.img_id, ref_record.depth_scale)

    import imageio
    imageio.imwrite(out_dir / "input_full_image.png", ref_record.rgb)
    imageio.imwrite(out_dir / "input_mask.png", (ref_record.mask.astype("uint8") * 255))

    import numpy as np
    import torch
    from inference import Inference
    from pytorch3d.transforms import Transform3d
    from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera

    config_path = f"checkpoints/{args.tag}/pipeline.yaml"
    inference = Inference(config_path, compile=False)
    print("pipeline loaded")

    device = inference._pipeline.device if hasattr(inference, "_pipeline") else "cuda"

    raw_pointmap = backproject_full_image(depth_m, ref_record.K)  # (H, W, 3), BOP/OpenCV convention, meters
    pointmap_t = torch.from_numpy(raw_pointmap).to(device)

    # UNVERIFIED: this assumes "R3 camera space" (the source of this exact
    # transform, imported verbatim from the real module) == BOP/OpenCV camera
    # convention. See module docstring.
    camera_convention_transform = Transform3d().rotate(
        camera_to_pytorch3d_camera(device=device).rotation
    ).to(device)
    pointmap_t = camera_convention_transform.transform_points(pointmap_t)

    output = inference(ref_record.rgb, ref_record.mask, seed=args.seed, pointmap=pointmap_t)
    print("inference done:", list(output.keys()))
    print("peak GPU memory (GB):", torch.cuda.max_memory_allocated() / 1e9)
    print("estimated rotation:", output.get("rotation"))
    print("estimated translation:", output.get("translation"))
    print("estimated scale:", output.get("scale"))

    ply_path = out_dir / "gaussian.ply"
    gaussian = output["gaussian"]
    gaussian = gaussian[0] if isinstance(gaussian, list) else gaussian
    gaussian.save_ply(str(ply_path))
    print(f"gaussian point cloud saved: {ply_path}")

    from sam3d_objects.model.backbone.tdfy_dit.utils.render_utils import render_video
    video = render_video(gaussian, num_frames=args.num_frames, backend="gsplat")["color"]
    imageio.mimsave(str(out_dir / "turntable.mp4"), video, fps=30, codec="libx264")
    print(f"turntable video saved: {out_dir / 'turntable.mp4'}")

    print(f"\nall outputs in: {out_dir}")
    print("\nREMINDER: this script's pointmap coordinate-frame assumption is UNVERIFIED -- "
          "compare this result against the same reference's non-depth-conditioned result "
          "(test_bop_object.py) before trusting it.")


if __name__ == "__main__":
    main()
