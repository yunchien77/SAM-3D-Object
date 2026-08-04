#!/usr/bin/env python3
"""Depth-conditioned twin of generate_all_references.py: same batch/resume
structure (loads the model once, skips any reference that already has a
meta.json, appends to generation_log.jsonl), but feeds SAM 3D Objects real
BOP ground-truth depth (backprojected into a pointmap, see
test_bop_object_with_depth.py) instead of letting it estimate depth
internally via MoGe.

Validated across 4 real BOP references (tudl dragon, lmo eggbox, lmo glue,
ycbv bowl -- see test_bop_object_with_depth.py's module docstring): this is
neutral-to-slightly-better on objects MoGe already handles well, and a large
improvement (32-96% -> <2% translation error) on textureless/symmetric/
concave objects where MoGe's monocular depth estimate is unreliable. Since
real BOP depth costs nothing extra to use, prefer this over
generate_all_references.py's MoGe-only path going forward.

Writes to a SEPARATE --out-dir from generate_all_references.py by default
(sam3d_assets_depth/, not sam3d_assets/) so the two can be compared before
fully switching over, and so a currently-running MoGe-only batch is
unaffected.

Usage:
    conda activate sam3d-objects
    cd /media/nvidia/F/cherry/sam-3d-objects
    python generate_all_references_depth.py --datasets lmo,ycbv,tudl \
        --out-dir /media/nvidia/F/cherry/sam3d_assets_depth
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

UNOPOSE_ROOT = Path("/media/nvidia/F/cherry/UNOPose")
DEFAULT_OUT_ROOT = Path("/media/nvidia/F/cherry/sam3d_assets_depth")

if str(UNOPOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(UNOPOSE_ROOT))
sys.path.append("notebook")

from scripts.synth_ref_pipeline import bop_io  # noqa: E402
from test_bop_object_with_depth import backproject_full_image  # noqa: E402

from generate_all_references import ORIGINAL_REF_JSON_NAME, build_unique_reference_list  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default="lmo,ycbv,tudl", help="comma-separated: lmo,ycbv,tudl")
    parser.add_argument("--data-dir", default=str(UNOPOSE_ROOT / "datasets" / "BOP_DATASETS"))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--tag", default="hf", help="checkpoint tag under checkpoints/<tag>/pipeline.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="only process the first N unique references")
    parser.add_argument("--with-preview", action="store_true",
                         help="also render+save a short turntable.mp4 (slower, for spot-checking)")
    args = parser.parse_args()

    datasets = args.datasets.split(",")
    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    refs = build_unique_reference_list(data_dir, datasets)
    if args.limit is not None:
        refs = refs[: args.limit]
    print(f"{len(refs)} unique references to process (datasets={datasets})")

    import imageio
    import torch
    from inference import Inference
    from pytorch3d.transforms import Transform3d
    from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera

    config_path = f"checkpoints/{args.tag}/pipeline.yaml"
    print("loading model ...")
    t0 = time.time()
    inference = Inference(config_path, compile=False)
    print(f"model loaded in {time.time() - t0:.1f}s")
    device = inference._pipeline.device if hasattr(inference, "_pipeline") else "cuda"

    camera_convention_transform = Transform3d().rotate(
        camera_to_pytorch3d_camera(device=device).rotation
    ).to(device)

    log_path = out_root / "generation_log.jsonl"
    n_done = n_skipped = n_failed = 0

    with open(log_path, "a") as log_f:
        for i, (ds, ref_scene_id, ref_im_id, obj_id) in enumerate(refs):
            out_dir = out_root / ds / f"{ref_scene_id}_{ref_im_id}_{obj_id}"
            meta_path = out_dir / "meta.json"

            if meta_path.exists():
                n_skipped += 1
                continue

            print(f"[{i+1}/{len(refs)}] {ds} ref={ref_scene_id}/{ref_im_id} obj={obj_id}", flush=True)
            t_start = time.time()
            try:
                ref_record = bop_io.load_reference_record(data_dir, ds, ref_scene_id, ref_im_id, obj_id)
                if ref_record is None:
                    raise ValueError("reference not found (check scene_gt.json / mask_visib)")

                depth_m = bop_io.load_depth_meters(ref_record.scene_folder, ref_record.img_id,
                                                    ref_record.depth_scale)
                raw_pointmap = backproject_full_image(depth_m, ref_record.K)
                pointmap_t = torch.from_numpy(raw_pointmap).to(device)
                pointmap_t = camera_convention_transform.transform_points(pointmap_t)

                out_dir.mkdir(parents=True, exist_ok=True)
                output = inference(ref_record.rgb, ref_record.mask, seed=args.seed, pointmap=pointmap_t)

                gaussian = output["gaussian"]
                gaussian = gaussian[0] if isinstance(gaussian, list) else gaussian
                gaussian.save_ply(str(out_dir / "gaussian.ply"))

                def to_list(x):
                    return x.detach().cpu().tolist() if hasattr(x, "detach") else x

                meta = dict(
                    dataset=ds, ref_scene_id=ref_scene_id, ref_im_id=ref_im_id, obj_id=obj_id,
                    seed=args.seed, depth_conditioned=True,
                    aabb=gaussian.init_params["aabb"],
                    sh_degree=gaussian.init_params["sh_degree"],
                    rotation=to_list(output.get("rotation")),
                    translation=to_list(output.get("translation")),
                    scale=to_list(output.get("scale")),
                    elapsed_seconds=time.time() - t_start,
                )

                if args.with_preview:
                    from sam3d_objects.model.backbone.tdfy_dit.utils.render_utils import render_video
                    video = render_video(gaussian, num_frames=60, backend="gsplat")["color"]
                    imageio.mimsave(str(out_dir / "turntable.mp4"), video, fps=30, codec="libx264")
                    if output.get("glb") is not None:
                        output["glb"].export(str(out_dir / "mesh.glb"))

                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)

                elapsed = time.time() - t_start
                log_f.write(json.dumps(dict(dataset=ds, ref_scene_id=ref_scene_id, ref_im_id=ref_im_id,
                                             obj_id=obj_id, status="ok", elapsed_seconds=elapsed)) + "\n")
                log_f.flush()
                n_done += 1
                print(f"  done in {elapsed:.1f}s -> {out_dir}")

            except Exception as e:  # keep a long batch job alive across a single bad entry
                traceback.print_exc()
                log_f.write(json.dumps(dict(dataset=ds, ref_scene_id=ref_scene_id, ref_im_id=ref_im_id,
                                             obj_id=obj_id, status="error",
                                             error=f"{type(e).__name__}: {e}")) + "\n")
                log_f.flush()
                n_failed += 1
                torch.cuda.empty_cache()

    print(f"\nsummary: done={n_done} skipped(already existed)={n_skipped} failed={n_failed} "
          f"total={len(refs)}")
    print(f"log: {log_path}")


if __name__ == "__main__":
    main()
