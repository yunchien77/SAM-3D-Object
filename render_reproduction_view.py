#!/usr/bin/env python3
"""Render ONE extra candidate per reference asset: a fully-synthetic render
that reproduces the ORIGINAL reference photo's own viewing angle (not the
real photo itself -- a render of it, from the same relative camera pose).

Derivation (see pipeline_sam3d.compose_final_pose): that function computes
    R_final = R_view @ R_meta_bop.T @ ref_R
    t_final_m = R_view @ (R_meta_bop.T @ (ref_t_m - t_meta_bop_m)) + s_sam * t_view
Setting R_view = R_meta_bop and t_view = t_meta_bop_m / s_sam makes
R_final == ref_R and t_final_m == ref_t_m exactly (by direct substitution,
verified algebraically) -- i.e. this specific (R_view, t_view) choice is,
by construction, "render at the same angle as the original reference photo".
This does NOT depend on any query or even on ref_record -- only on `meta`
-- so it's computed once per reference asset, same as any other Stage 2
candidate, and slots into the SAME candidate pool downstream (Stage 3 sees
it as just another view, e.g. view_index=-1) rather than a separate fallback
code path.

Purpose: give the selection pipeline a "safe" option that's provably as
accurate as just using the original reference, WITHOUT ever outputting a
real photo -- addresses the concern that a real-photo fallback would be a
domain mismatch against UNOPose's all-synthetic training data.

Usage:
    conda activate sam3d-objects
    cd /media/nvidia/F/cherry/sam-3d-objects
    python render_reproduction_view.py \
        --assets-dir /media/nvidia/F/cherry/sam3d_assets \
        --out-dir /media/nvidia/F/cherry/sam3d_renders \
        --ref-keys lmo/2_1133_5,lmo/2_598_6,lmo/2_699_8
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


def reproduction_view_extrinsics(meta: dict):
    """Returns a 4x4 numpy array: canonical Gaussian frame -> render camera,
    such that compose_final_pose(meta, ref_R, ref_t, THIS) == (ref_R, ref_t)
    exactly, for ANY ref_R/ref_t (verified algebraically, not just for one
    case)."""
    import numpy as np
    R_FLIP = np.diag([-1.0, -1.0, 1.0])
    R_meta = _quaternion_wxyz_to_matrix(np.array(meta["rotation"], dtype=np.float64).reshape(4))
    t_sam_m = np.array(meta["translation"], dtype=np.float64).reshape(3)
    s_sam = float(np.array(meta["scale"], dtype=np.float64).reshape(3)[0])

    R_meta_bop = R_FLIP @ R_meta
    t_meta_bop_m = R_FLIP @ t_sam_m

    R_view = R_meta_bop
    t_view = t_meta_bop_m / s_sam

    ext = np.eye(4)
    ext[:3, :3] = R_view
    ext[:3, 3] = t_view
    return ext


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ref-keys", required=True, help="comma-separated <dataset>/<ref_key> list")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--fov-deg", type=float, default=40.0)
    args = parser.parse_args()

    assets_dir = Path(args.assets_dir)
    out_root = Path(args.out_dir)

    import torch
    import numpy as np
    import imageio
    import utils3d
    from sam3d_objects.model.backbone.tdfy_dit.representations.gaussian.gaussian_model import Gaussian
    from sam3d_objects.model.backbone.tdfy_dit.utils.render_utils import render_frames

    for item in args.ref_keys.split(","):
        dataset, ref_key = item.split("/", 1)
        asset_dir = assets_dir / dataset / ref_key
        meta = json.load(open(asset_dir / "meta.json"))

        ext_np = reproduction_view_extrinsics(meta)
        extrinsics = torch.from_numpy(ext_np).float().cuda()
        intrinsics = utils3d.torch.intrinsics_from_fov_xy(
            torch.tensor(np.radians(args.fov_deg)).float().cuda(),
            torch.tensor(np.radians(args.fov_deg)).float().cuda(),
        )

        gaussian = Gaussian(aabb=meta["aabb"], sh_degree=meta["sh_degree"])
        gaussian.load_ply(str(asset_dir / "gaussian.ply"))

        frames = render_frames(
            gaussian, [extrinsics], [intrinsics],
            {"resolution": args.resolution, "bg_color": (1, 1, 1), "backend": "gsplat"},
            verbose=False,
        )

        out_dir = out_root / dataset / ref_key
        out_dir.mkdir(parents=True, exist_ok=True)
        rgb = (frames["color"][0] * 255).clip(0, 255).astype("uint8") if frames["color"][0].max() <= 1.0 \
            else frames["color"][0].astype("uint8")
        imageio.imwrite(str(out_dir / "view_repro_rgb.png"), rgb)

        depth_saved = False
        if "depth" in frames and frames["depth"] is not None and frames["depth"][0] is not None:
            depth_mm = np.clip(np.round(frames["depth"][0] * 1000.0), 0, 65535).astype("uint16")
            imageio.imwrite(str(out_dir / "view_repro_depth.png"), depth_mm)
            depth_saved = True

        # append this view to views_meta.json under view_index=-1 (reserved,
        # never used by the regular Fibonacci-sphere sampling which starts at 0)
        views_meta_path = out_dir / "views_meta.json"
        views_meta = json.load(open(views_meta_path))
        views_meta["views"] = [v for v in views_meta["views"] if v["view_index"] != -1]
        views_meta["views"].append(dict(
            view_index=-1, delta_polar_deg=None, delta_azimuth_deg=None,
            intrinsics_normalized=intrinsics.detach().cpu().tolist(),
            extrinsics=extrinsics.detach().cpu().tolist(),
            resolution=args.resolution, fov_deg=args.fov_deg, radius=None,
            is_reproduction_of_original_reference=True,
        ))
        with open(views_meta_path, "w") as f:
            json.dump(views_meta, f, indent=2)

        print(f"{dataset}/{ref_key}: saved view_repro_rgb.png"
              f"{' + view_repro_depth.png' if depth_saved else ' (no depth from renderer)'}, "
              f"appended view_index=-1 to views_meta.json")


if __name__ == "__main__":
    main()
