#!/usr/bin/env python3
"""Standalone spike script: run a real BOP reference image (full scene, not
pre-cropped -- SAM 3D Objects wants the object's mask merged into an RGBA
alpha channel of the *full* image, not a pre-cropped/white-background crop
like Zero123/TRELLIS used) through SAM 3D Objects, and save the 3D outputs +
pose to a permanent location (not /tmp).

Must be run with the `sam3d-objects` conda env active, from this repo's root
(checkpoints/ and notebook/ are looked up relative to cwd):

    conda activate sam3d-objects
    cd /media/nvidia/F/cherry/sam-3d-objects
    python test_bop_object.py --dataset lmo --ref-scene-id 2 --ref-im-id 598 --obj-id 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

UNOPOSE_ROOT = Path("/media/nvidia/F/cherry/UNOPose")
DEFAULT_OUT_ROOT = Path("/media/nvidia/F/cherry/sam3d_test_outputs")

if str(UNOPOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(UNOPOSE_ROOT))
sys.path.append("notebook")

from scripts.synth_ref_pipeline import bop_io  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-dir", default=str(UNOPOSE_ROOT / "datasets" / "BOP_DATASETS"))
    parser.add_argument("--ref-scene-id", type=int, required=True)
    parser.add_argument("--ref-im-id", type=int, required=True)
    parser.add_argument("--obj-id", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="hf")
    parser.add_argument("--num-frames", type=int, default=150, help="turntable video frame count")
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

    import imageio
    imageio.imwrite(out_dir / "input_full_image.png", ref_record.rgb)
    imageio.imwrite(out_dir / "input_mask.png", (ref_record.mask.astype("uint8") * 255))

    import torch
    from inference import Inference

    config_path = f"checkpoints/{args.tag}/pipeline.yaml"
    inference = Inference(config_path, compile=False)
    print("pipeline loaded")

    output = inference(ref_record.rgb, ref_record.mask, seed=args.seed)
    print("inference done:", list(output.keys()))
    print("peak GPU memory (GB):", torch.cuda.max_memory_allocated() / 1e9)
    print("estimated rotation:", output.get("rotation"))
    print("estimated translation:", output.get("translation"))
    print("estimated scale:", output.get("scale"))

    ply_path = out_dir / "gaussian.ply"
    output["gs"].save_ply(str(ply_path))
    print(f"gaussian point cloud saved: {ply_path}")

    if output.get("glb") is not None:
        glb_path = out_dir / "mesh.glb"
        output["glb"].export(str(glb_path))
        print(f"mesh saved: {glb_path}")

    gaussian = output["gaussian"]
    gaussian = gaussian[0] if isinstance(gaussian, list) else gaussian

    from sam3d_objects.model.backbone.tdfy_dit.utils.render_utils import render_video
    # backend="gsplat": diff_gaussian_rasterization ("inria" backend, the default)
    # isn't installed in this env; gsplat is already present and works just as well.
    video = render_video(gaussian, num_frames=args.num_frames, backend="gsplat")["color"]
    video_path = out_dir / "turntable.mp4"
    imageio.mimsave(str(video_path), video, fps=30, codec="libx264")
    print(f"turntable video saved: {video_path}")

    print(f"\nall outputs in: {out_dir}")


if __name__ == "__main__":
    main()
