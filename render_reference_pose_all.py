#!/usr/bin/env python3
"""Stage 2 variant: instead of 128 candidate views sampled around the sphere,
render exactly ONE view per asset -- the view that reproduces the asset's OWN
ORIGINAL reference photo's pose exactly (angle error ~0 by construction, pure
algebra, no query/oracle search involved). Used to test whether the full-
dataset accuracy drop (found 2026-08-07 for lmo/tudl) is caused by imperfect
candidate-angle selection, or by SAM3D reconstruction/rendering fidelity being
inherently worse than a real photo even at zero angle error.

Derivation (same as compose_final_pose's docstring, and the same one used in
render_candidate_views.py's _radius_from_ground_truth):
  R_view = R_meta_bop
  t_view = t_meta_bop_m / s_sam
gives, via compose_final_pose, R_final == ref_R and t_final == ref_t_mm
exactly (to floating point) -- confirmed by the existing test suite
(test_pipeline_sam3d.py) and the reference-pose render checks done earlier
this session.

Usage:
    conda activate sam3d-objects
    cd /media/nvidia/F/cherry/sam-3d-objects
    python render_reference_pose_all.py \
        --assets-dir /media/nvidia/F/cherry/sam3d_assets_depth \
        --out-dir /media/nvidia/F/cherry/sam3d_renders_referencepose \
        --dataset lmo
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

DATA_DIR_DEFAULT = UNOPOSE_ROOT / "datasets" / "BOP_DATASETS"
_R_FLIP_PYTORCH3D_TO_BOP = [-1.0, -1.0, 1.0]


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


def find_assets(assets_dir: Path, dataset: str):
    for meta_path in sorted((assets_dir / dataset).glob("*/meta.json")):
        asset_dir = meta_path.parent
        meta = json.load(open(meta_path))
        yield (meta["ref_scene_id"], meta["ref_im_id"], meta["obj_id"], asset_dir)


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dataset", required=True, choices=["lmo", "ycbv", "tudl"])
    parser.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    parser.add_argument("--fov-deg", type=float, default=40.0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    assets_dir = Path(args.assets_dir)
    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir) / args.dataset
    out_root.mkdir(parents=True, exist_ok=True)

    assets = list(find_assets(assets_dir, args.dataset))
    if args.limit is not None:
        assets = assets[: args.limit]
    print(f"{len(assets)} assets to render (1 view each)")

    import imageio
    import torch
    from sam3d_objects.model.backbone.tdfy_dit.representations.gaussian.gaussian_model import Gaussian
    from sam3d_objects.model.backbone.tdfy_dit.utils.render_utils import render_frames
    import utils3d

    n_done = n_skipped = n_failed = 0
    for i, (ref_scene_id, ref_im_id, obj_id, asset_dir) in enumerate(assets):
        ref_key = f"{ref_scene_id}_{ref_im_id}_{obj_id}"
        out_dir = out_root / ref_key
        done_marker = out_dir / "view_meta.json"
        if done_marker.exists():
            n_skipped += 1
            continue

        print(f"[{i+1}/{len(assets)}] {args.dataset} ref={ref_scene_id}/{ref_im_id} obj={obj_id}", flush=True)
        try:
            meta = json.load(open(asset_dir / "meta.json"))
            s_sam = float(meta["scale"][0][0] if isinstance(meta["scale"][0], list) else meta["scale"][0])
            q = np.array(meta["rotation"], dtype=np.float64).reshape(4)
            t_sam = np.array(meta["translation"], dtype=np.float64).reshape(3)

            R_meta = _quaternion_wxyz_to_matrix(q).T
            R_meta_bop = np.diag(_R_FLIP_PYTORCH3D_TO_BOP) @ R_meta
            t_meta_bop_m = np.diag(_R_FLIP_PYTORCH3D_TO_BOP) @ t_sam

            R_view = R_meta_bop
            t_view = t_meta_bop_m / s_sam

            gaussian = Gaussian(aabb=meta["aabb"], sh_degree=meta["sh_degree"])
            gaussian.load_ply(str(asset_dir / "gaussian.ply"))

            extr = torch.eye(4, dtype=torch.float32).cuda()
            extr[:3, :3] = torch.tensor(R_view, dtype=torch.float32)
            extr[:3, 3] = torch.tensor(t_view, dtype=torch.float32)
            fov = torch.deg2rad(torch.tensor(args.fov_deg)).cuda()
            intr = utils3d.torch.intrinsics_from_fov_xy(fov, fov)

            frames = render_frames(
                gaussian, [extr], [intr],
                {"resolution": args.resolution, "bg_color": (1, 1, 1), "backend": "gsplat"},
                verbose=False,
            )

            out_dir.mkdir(parents=True, exist_ok=True)
            rgb = frames["color"][0]
            rgb = (rgb * 255).clip(0, 255).astype("uint8") if rgb.max() <= 1.0 else rgb.astype("uint8")
            imageio.imwrite(str(out_dir / "view_rgb.png"), rgb)

            if "depth" in frames and frames["depth"] is not None and frames["depth"][0] is not None:
                depth = frames["depth"][0]
                depth_mm = np.clip(np.round(depth * s_sam * 1000.0), 0, 65535).astype("uint16")
                imageio.imwrite(str(out_dir / "view_depth.png"), depth_mm)

            intr_l = intr.detach().cpu().tolist() if hasattr(intr, "detach") else intr
            extr_l = extr.detach().cpu().tolist() if hasattr(extr, "detach") else extr
            with open(done_marker, "w") as f:
                json.dump(dict(dataset=args.dataset, ref_scene_id=ref_scene_id, ref_im_id=ref_im_id,
                                obj_id=obj_id, intrinsics_normalized=intr_l, extrinsics=extr_l,
                                resolution=args.resolution, fov_deg=args.fov_deg), f, indent=2)
            n_done += 1

        except Exception as e:
            import traceback
            traceback.print_exc()
            n_failed += 1
            torch.cuda.empty_cache()

    print(f"\nsummary: done={n_done} skipped={n_skipped} failed={n_failed} total={len(assets)}")


if __name__ == "__main__":
    main()
