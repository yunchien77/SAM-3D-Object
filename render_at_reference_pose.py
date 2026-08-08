"""
Diagnostic: render each asset EXACTLY at its own original-reference-photo pose
(reverse-engineered directly from meta.json's own registration, not from any
query/ground-truth pose), and compare to the real reference photo.

This isolates two possible causes of the "render looks rotated vs the photo"
symptom seen when rendering at the QUERY pose:
  (a) a coordinate-convention bug in compose_final_pose / the renderer's
      extrinsics wiring -- if so, this reference-pose render (which needs no
      external ground truth, just meta.json's own numbers) will ALSO look
      rotated relative to the real reference photo.
  (b) SAM3D's reconstruction is fine at the pose it was fit from, but doesn't
      generalize well to novel (query) viewpoints -- if so, this
      reference-pose render should closely match the real reference photo,
      and the query-pose mismatch is a separate, reconstruction-quality issue.

Derivation: compose_final_pose defines
    R_final = R_view @ R_meta_bop.T @ ref_R
    t_final_m = R_view @ (R_meta_bop.T @ (ref_t_m - t_meta_bop_m)) + s_sam * t_view
Setting R_final = ref_R forces R_view = R_meta_bop. Substituting that into the
t_final_m equation and setting t_final_m = ref_t_m forces t_view = t_meta_bop_m / s_sam.
This is the unique view_extrinsics that makes compose_final_pose's output
EXACTLY reproduce the real reference pose -- pure algebra, no rendering or
ground truth needed to derive it (same reverse-engineering approach already
validated for the query-pose case).

Usage (run in the sam3d-objects conda env):
    conda activate sam3d-objects
    cd /media/nvidia/F/cherry/sam-3d-objects
    python render_at_reference_pose.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LIDRA_SKIP_INIT", "true")
os.environ.setdefault("CUDA_HOME", os.environ.get("CONDA_PREFIX", ""))

import numpy as np
from PIL import Image

UNOPOSE_ROOT = Path("/media/nvidia/F/cherry/UNOPose")
sys.path.insert(0, str(UNOPOSE_ROOT))
from scripts.synth_ref_pipeline import bop_io  # noqa: E402

DATA_DIR = UNOPOSE_ROOT / "datasets" / "BOP_DATASETS"
ASSET_DIRS = {
    "moge": Path("/media/nvidia/F/cherry/sam3d_assets"),
    "depth": Path("/media/nvidia/F/cherry/sam3d_assets_depth"),
}
OUT_DIR = Path("/media/nvidia/F/cherry/sam3d_query_pose_check")

_R_FLIP_PYTORCH3D_TO_BOP = np.diag([-1.0, -1.0, 1.0])


def _quaternion_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n if n > 0 else 0.0
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def _autocrop_and_resize(img: Image.Image, out_size: int = 256, pad_ratio: float = 0.15) -> Image.Image:
    arr = np.array(img.convert("RGB"))
    fg = ~np.all(arr > 250, axis=-1)
    if not fg.any():
        return img.resize((out_size, out_size))
    ys, xs = np.nonzero(fg)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y2 - y1, x2 - x1
    pad = int(round(max(h, w) * pad_ratio))
    H, W = arr.shape[:2]
    py1, py2 = max(0, y1 - pad), min(H, y2 + pad)
    px1, px2 = max(0, x1 - pad), min(W, x2 + pad)
    crop = arr[py1:py2, px1:px2]
    side = max(crop.shape[0], crop.shape[1])
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    yoff, xoff = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[yoff:yoff + crop.shape[0], xoff:xoff + crop.shape[1]] = crop
    return Image.fromarray(canvas).resize((out_size, out_size), Image.LANCZOS)


CASES = [
    dict(name="cat", dataset="lmo", ref_scene_id=2, ref_im_id=598, obj_id=6),
    dict(name="driller", dataset="lmo", ref_scene_id=2, ref_im_id=699, obj_id=8),
]


def main():
    import torch
    from sam3d_objects.model.backbone.tdfy_dit.representations.gaussian.gaussian_model import Gaussian
    from sam3d_objects.model.backbone.tdfy_dit.utils.render_utils import render_frames
    import utils3d

    for case in CASES:
        name, dataset, ref_scene_id, ref_im_id, obj_id = (
            case["name"], case["dataset"], case["ref_scene_id"], case["ref_im_id"], case["obj_id"]
        )
        ref_key = f"{ref_scene_id}_{ref_im_id}_{obj_id}"
        out_dir = OUT_DIR / f"{name}_at_reference_pose"
        out_dir.mkdir(parents=True, exist_ok=True)

        ref_record = bop_io.load_reference_record(str(DATA_DIR), dataset, ref_scene_id, ref_im_id, obj_id)
        real_crop = bop_io.crop_object_on_white(ref_record, 256)
        real_crop.save(out_dir / "real_reference_photo_256.png")

        for recon_tag, assets_dir in ASSET_DIRS.items():
            asset_dir = assets_dir / dataset / ref_key
            if not (asset_dir / "meta.json").exists():
                print(f"{name} [{recon_tag}]: SKIP, no asset at {asset_dir}")
                continue
            meta = json.load(open(asset_dir / "meta.json"))

            q = np.array(meta["rotation"], dtype=np.float64).reshape(4)
            t_sam_m = np.array(meta["translation"], dtype=np.float64).reshape(3)
            s_sam = float(np.array(meta["scale"], dtype=np.float64).reshape(3)[0])

            gaussian = Gaussian(aabb=meta["aabb"], sh_degree=meta["sh_degree"])
            gaussian.load_ply(str(asset_dir / "gaussian.ply"))

            # fixed formula: R_meta needs the .T (see pipeline_sam3d.py compose_final_pose)
            R_meta = _quaternion_wxyz_to_matrix(q).T
            R_meta_bop = _R_FLIP_PYTORCH3D_TO_BOP @ R_meta
            t_meta_bop_m = _R_FLIP_PYTORCH3D_TO_BOP @ t_sam_m

            R_view = R_meta_bop
            # pure framing safety margin (pulls the camera back along the same
            # ray) -- the algebraically-exact t_view sometimes places the
            # object close enough to clip the fixed 512x512/fov=40 canvas
            # (confirmed for driller_depth: raw t_view's bbox touched y=0);
            # this does NOT change orientation, only zoom, so it's safe for a
            # visual sanity check like this one.
            t_view = (t_meta_bop_m / s_sam) * 1.5

            extr = torch.eye(4, dtype=torch.float32).cuda()
            extr[:3, :3] = torch.tensor(R_view, dtype=torch.float32)
            extr[:3, 3] = torch.tensor(t_view, dtype=torch.float32)

            fov = torch.deg2rad(torch.tensor(40.0)).cuda()
            intr = utils3d.torch.intrinsics_from_fov_xy(fov, fov)

            frames = render_frames(
                gaussian, [extr], [intr],
                {"resolution": 512, "bg_color": (1, 1, 1), "backend": "gsplat"},
                verbose=False,
            )
            rgb = frames["color"][0]
            rgb = (rgb * 255).clip(0, 255).astype("uint8") if rgb.max() <= 1.0 else rgb.astype("uint8")
            render_img = Image.fromarray(rgb)

            cropped = _autocrop_and_resize(render_img)
            cropped.save(out_dir / f"rendered_{recon_tag}_fixed_cropped.png")
            print(f"{name} [{recon_tag}]: saved -> {out_dir}/rendered_{recon_tag}_fixed_cropped.png")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
