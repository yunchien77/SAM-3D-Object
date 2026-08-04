#!/usr/bin/env python3
"""Batch-generate a SAM 3D Objects 3D asset (Gaussian splat) for every unique
(dataset, ref_scene_id, ref_im_id, obj_id) reference used across the existing
*_test_ref_targets_crossscene_rot50.json pairing files -- this is "Stage 1" of
a from-scratch replacement for the Zero123-based synth_ref_pipeline, analogous
to run_pipeline.py there.

Unlike the ad hoc timing test (which spawned one fresh `python` process per
entry, paying ~13-15s of model-load overhead every time), this script loads
the model ONCE and loops over all references in a single process.

Only saves what's needed to re-render views later without rerunning
inference: `gaussian.ply` + `meta.json` (aabb needed to reconstruct the
Gaussian object, plus the estimated rotation/translation/scale and
provenance). Does NOT render a turntable video or export a mesh by default
(that was only for visual spot-checking earlier) -- pass --with-preview to
also save those for a handful of entries.

Resumable: skips any reference that already has a `meta.json` in its output
directory, so an interrupted run (or a deliberate `--limit` subset first) can
just be re-invoked with the same arguments to pick up where it left off.

Usage:
    conda activate sam3d-objects
    cd /media/nvidia/F/cherry/sam-3d-objects
    python generate_all_references.py --datasets lmo,ycbv,tudl \
        --out-dir /media/nvidia/F/cherry/sam3d_assets

    # quick test first:
    python generate_all_references.py --datasets lmo --limit 5 --with-preview
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

UNOPOSE_ROOT = Path("/media/nvidia/F/cherry/UNOPose")
DEFAULT_OUT_ROOT = Path("/media/nvidia/F/cherry/sam3d_assets")

if str(UNOPOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(UNOPOSE_ROOT))
sys.path.append("notebook")

from scripts.synth_ref_pipeline import bop_io  # noqa: E402

ORIGINAL_REF_JSON_NAME = {
    "lmo": "lmo_test_ref_targets_crossscene_rot50.json",
    "ycbv": "test_ref_targets_crossscene_rot50.json",
    "tudl": "tudl_test_ref_targets_crossscene_rot50.json",
}


def build_unique_reference_list(data_dir: Path, datasets: list[str]) -> list[tuple[str, int, int, int]]:
    """One entry per distinct (dataset, ref_scene_id, ref_im_id, obj_id) --
    the crossscene pairing json pairs most queries with a *different*
    reference photo even for the same object, so de-duplication only saves
    ~1-24% depending on dataset (verified empirically), but it's free to do."""
    rows = []
    for ds in datasets:
        path = data_dir / ds / ORIGINAL_REF_JSON_NAME[ds]
        entries = json.load(open(path))
        seen = set()
        for e in entries:
            key = (e["ref_scene_id"], e["ref_im_id"], e["obj_id"])
            if key not in seen:
                seen.add(key)
                rows.append((ds, e["ref_scene_id"], e["ref_im_id"], e["obj_id"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default="lmo,ycbv,tudl", help="comma-separated: lmo,ycbv,tudl")
    parser.add_argument("--data-dir", default=str(UNOPOSE_ROOT / "datasets" / "BOP_DATASETS"))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--tag", default="hf", help="checkpoint tag under checkpoints/<tag>/pipeline.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="only process the first N unique references")
    parser.add_argument("--with-preview", action="store_true",
                         help="also render+save a short turntable.mp4 and mesh.glb (slower, for spot-checking)")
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

    config_path = f"checkpoints/{args.tag}/pipeline.yaml"
    print("loading model ...")
    t0 = time.time()
    inference = Inference(config_path, compile=False)
    print(f"model loaded in {time.time() - t0:.1f}s")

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

                out_dir.mkdir(parents=True, exist_ok=True)
                output = inference(ref_record.rgb, ref_record.mask, seed=args.seed)

                gaussian = output["gaussian"]
                gaussian = gaussian[0] if isinstance(gaussian, list) else gaussian
                gaussian.save_ply(str(out_dir / "gaussian.ply"))

                def to_list(x):
                    return x.detach().cpu().tolist() if hasattr(x, "detach") else x

                meta = dict(
                    dataset=ds, ref_scene_id=ref_scene_id, ref_im_id=ref_im_id, obj_id=obj_id,
                    seed=args.seed,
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

            except Exception as e:  # keep a ~20-30h job alive across a single bad entry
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
