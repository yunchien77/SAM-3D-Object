#!/usr/bin/env python3
"""Decisive sanity check: render the SAM3D asset at the QUERY's own real BOP
ground-truth pose (not any of the 128 sampled candidates), and compare that
render directly against the real query photo. If compose_final_pose's math
is correct, this render should look like a genuine match for the query --
if it visibly does NOT match even here, that's real evidence of a bug in the
pose composition math itself (not just "missing roll" or "bad candidate
selection", since this bypasses candidate selection entirely).

Derivation (inverting compose_final_pose's formula):
    R_final = R_view @ R_meta_bop.T @ ref_R  =  query_R  (target)
    => R_view = query_R @ ref_R.T @ R_meta_bop

    t_final_m = R_view @ (R_meta_bop.T @ (ref_t_m - t_meta_bop_m)) + s_sam * t_view  =  query_t_m
    => t_view = (query_t_m - R_view @ (R_meta_bop.T @ (ref_t_m - t_meta_bop_m))) / s_sam

Usage:
    conda activate sam3d-objects
    cd /media/nvidia/F/cherry/sam-3d-objects
    python render_at_query_pose.py --dataset lmo --ref-key 2_1133_5 \
        --query-scene-id 2 --query-im-id 3 --obj-id 5 \
        --out-dir /media/nvidia/F/cherry/sam3d_query_pose_check/kettle
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LIDRA_SKIP_INIT", "true")
os.environ.setdefault("CUDA_HOME", os.environ.get("CONDA_PREFIX", ""))

UNOPOSE_ROOT = Path("/media/nvidia/F/cherry/UNOPose")
if str(UNOPOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(UNOPOSE_ROOT))

from scripts.synth_ref_pipeline import bop_io  # noqa: E402


def _quaternion_wxyz_to_matrix(q):
    import numpy as np
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n if n > 0 else 0.0
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def view_extrinsics_for_target_pose(meta: dict, ref_R, ref_t_mm, target_R, target_t_mm):
    """Inverse of pipeline_sam3d.compose_final_pose: given a TARGET pose
    (e.g. the query's own real ground truth), solve for the view_extrinsics
    that would make compose_final_pose reproduce that exact target."""
    import numpy as np
    R_FLIP = np.diag([-1.0, -1.0, 1.0])
    R_meta = _quaternion_wxyz_to_matrix(np.array(meta["rotation"], dtype=np.float64).reshape(4))
    t_sam_m = np.array(meta["translation"], dtype=np.float64).reshape(3)
    s_sam = float(np.array(meta["scale"], dtype=np.float64).reshape(3)[0])
    R_meta_bop = R_FLIP @ R_meta
    t_meta_bop_m = R_FLIP @ t_sam_m

    ref_R = np.array(ref_R, dtype=np.float64).reshape(3, 3)
    ref_t_m = np.array(ref_t_mm, dtype=np.float64).reshape(3) / 1000.0
    target_R = np.array(target_R, dtype=np.float64).reshape(3, 3)
    target_t_m = np.array(target_t_mm, dtype=np.float64).reshape(3) / 1000.0

    R_view = target_R @ ref_R.T @ R_meta_bop
    t_view = (target_t_m - R_view @ (R_meta_bop.T @ (ref_t_m - t_meta_bop_m))) / s_sam

    ext = np.eye(4)
    ext[:3, :3] = R_view
    ext[:3, 3] = t_view
    return ext


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--ref-key", required=True, help="<ref_scene_id>_<ref_im_id>_<obj_id>")
    parser.add_argument("--assets-dir", default="/media/nvidia/F/cherry/sam3d_assets")
    parser.add_argument("--query-scene-id", type=int, required=True)
    parser.add_argument("--query-im-id", type=int, required=True)
    parser.add_argument("--obj-id", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--fov-deg", type=float, default=40.0,
                         help="used only if --match-query-camera is not set")
    parser.add_argument("--match-query-camera", action="store_true",
                         help="derive width/height/fov_x/fov_y directly from the query image's own "
                              "real cam_K instead of using --resolution/--fov-deg -- matches the real "
                              "photo's aspect ratio and FOV exactly, avoiding perspective-distortion "
                              "mismatches from an arbitrary square/90deg render")
    args = parser.parse_args()

    ref_scene_id, ref_im_id, obj_id = args.ref_key.split("_")
    ref_scene_id, ref_im_id, obj_id = int(ref_scene_id), int(ref_im_id), int(obj_id)

    data_dir = UNOPOSE_ROOT / "datasets" / "BOP_DATASETS"
    ref_record = bop_io.load_reference_record(data_dir, args.dataset, ref_scene_id, ref_im_id, obj_id)
    query_record = bop_io.load_query_record(data_dir, args.dataset, args.query_scene_id, args.query_im_id, obj_id)

    meta = json.load(open(Path(args.assets_dir) / args.dataset / args.ref_key / "meta.json"))
    ext_np = view_extrinsics_for_target_pose(meta, ref_record.R, ref_record.t, query_record.R, query_record.t)

    # sanity-check via the same compose function used everywhere else, should read ~0.0000
    sys.path.insert(0, str(UNOPOSE_ROOT))
    from scripts.synth_ref_pipeline.pipeline_sam3d import compose_final_pose
    import numpy as np
    R_final, t_final_mm = compose_final_pose(meta, ref_record.R, ref_record.t, ext_np)
    R_err = np.degrees(np.arccos(np.clip((np.trace(query_record.R.T @ R_final) - 1) / 2, -1, 1)))
    t_err = np.linalg.norm(t_final_mm - query_record.t)
    print(f"sanity check: composed pose vs true query pose -- rotation err={R_err:.4f}deg, "
          f"translation err={t_err:.4f}mm (should both be ~0)")

    import torch
    import imageio
    import utils3d
    from sam3d_objects.model.backbone.tdfy_dit.representations.gaussian.gaussian_model import Gaussian
    from sam3d_objects.model.backbone.tdfy_dit.utils.render_utils import render_frames

    fov_deg = args.fov_deg
    if args.match_query_camera:
        # render_frames only supports SQUARE resolution (checked: gaussian_render.py's
        # GaussianRenderer.render uses a single `resolution` for both image_height and
        # image_width) -- can't match the real camera's 640x480 aspect ratio exactly,
        # but using a representative FOV (avg of the real fov_x/fov_y) at least fixes
        # the much bigger distortion mismatch from an arbitrary --fov-deg (e.g. 90,
        # nearly double the real ~45-58deg range).
        cam_json = json.load(open(data_dir / args.dataset / "test" / f"{args.query_scene_id:06d}" /
                                   "scene_camera.json"))
        K = np.array(cam_json[str(args.query_im_id)]["cam_K"]).reshape(3, 3)
        import imageio.v2 as imageio_v2
        rgb_probe = bop_io.find_rgb_path(
            bop_io.query_data_folder(data_dir, args.dataset) / f"{args.query_scene_id:06d}", args.query_im_id)
        h, w = imageio_v2.imread(rgb_probe).shape[:2]
        fov_x = 2 * np.degrees(np.arctan(w / 2 / K[0, 0]))
        fov_y = 2 * np.degrees(np.arctan(h / 2 / K[1, 1]))
        fov_deg = (fov_x + fov_y) / 2
        print(f"--match-query-camera: real fov_x={fov_x:.1f}deg fov_y={fov_y:.1f}deg "
              f"(image {w}x{h}) -- using averaged fov_deg={fov_deg:.1f} for this square render")

    extrinsics = torch.from_numpy(ext_np).float().cuda()
    intrinsics = utils3d.torch.intrinsics_from_fov_xy(
        torch.tensor(np.radians(fov_deg)).float().cuda(),
        torch.tensor(np.radians(fov_deg)).float().cuda(),
    )

    asset_dir = Path(args.assets_dir) / args.dataset / args.ref_key
    gaussian = Gaussian(aabb=meta["aabb"], sh_degree=meta["sh_degree"])
    gaussian.load_ply(str(asset_dir / "gaussian.ply"))

    frames = render_frames(
        gaussian, [extrinsics], [intrinsics],
        {"resolution": args.resolution, "bg_color": (1, 1, 1), "backend": "gsplat"},
        verbose=False,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = (frames["color"][0] * 255).clip(0, 255).astype("uint8") if frames["color"][0].max() <= 1.0 \
        else frames["color"][0].astype("uint8")
    imageio.imwrite(str(out_dir / "rendered_at_query_pose.png"), rgb)

    # also save the real query crop (white-bg, same convention) for direct comparison
    query_crop = bop_io.crop_object_on_white(query_record, args.resolution)
    query_crop.save(str(out_dir / "real_query_photo.png"))

    print(f"saved: {out_dir / 'rendered_at_query_pose.png'}")
    print(f"saved: {out_dir / 'real_query_photo.png'}")


if __name__ == "__main__":
    main()
