"""Builds the unlabeled PNG dataset for Stage 2(b) SSL pretraining.

Source: /project/6106383/shared/OPTIMUM_28mm_sweeps -- 248 full probe-sweep
cines (h5, "images" dataset, shape (n_frames, 833, 1372) uint8), spanning
multiple sites (UA/PU/UCB/OL/HU). This is a much richer unlabeled source
than the single-frame-per-case capsule mirror
(/project/6106383/shared/UA_annotated_capsule_v0, only 1 frame/case,
1125 cases total -- confirmed by direct inspection, not assumed) used
elsewhere in this project. Sampled at 8/248 files: mean ~180 frames/sweep,
so this source has roughly 44,000 frames total.

Subsamples every `--stride`-th frame per sweep (default 5) rather than
dumping all frames: adjacent sweep frames are near-duplicates (slow probe
motion), so keeping all of them buys little diversity for a lot of extra
disk/IO, without the dataset actually needing to be gigantic -- the SSL
run here is DOMAIN-ADAPTIVE continued pretraining from an already
general-purpose-pretrained DINOv3 checkpoint, not training from scratch,
so it doesn't need an ImageNet-scale corpus to be worthwhile.

Uses `dinov3.data.build_dataloader.MicrousDataset`'s own loading
convention (confirmed by reading it directly): it just
`Path(root).rglob("*.png")` -- any directory layout under one root works,
so this writes flat per-sweep subfolders without needing to match any
specific naming scheme.
"""
import argparse
import glob
import os

import h5py
import numpy as np
from PIL import Image

SWEEPS_ROOT = "/project/6106383/shared/OPTIMUM_28mm_sweeps"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/microus_ssl_pngs")
    ap.add_argument("--stride", type=int, default=5,
                     help="keep every Nth frame per sweep")
    ap.add_argument("--limit", type=int, default=None,
                     help="only process the first N sweep files (for a quick smoke test)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SWEEPS_ROOT, "**", "*.h5"), recursive=True))
    if args.limit:
        files = files[:args.limit]
    print(f"{len(files)} sweep files found")

    n_written = 0
    for i, fpath in enumerate(files):
        case_core = os.path.splitext(os.path.basename(fpath))[0]  # e.g. UA-160-002
        try:
            with h5py.File(fpath, "r") as f:
                images = f["images"]
                n_frames = images.shape[0]
                idxs = range(0, n_frames, args.stride)
                case_dir = os.path.join(args.out_dir, case_core)
                os.makedirs(case_dir, exist_ok=True)
                for j in idxs:
                    frame = images[j]
                    Image.fromarray(frame).save(os.path.join(case_dir, f"frame_{j:04d}.png"))
                    n_written += 1
        except Exception as e:
            print(f"  SKIPPED {case_core}: {e}")
            continue
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(files)} sweeps processed, {n_written} PNGs written so far", flush=True)

    print(f"done: {n_written} PNGs written to {args.out_dir}")


if __name__ == "__main__":
    main()
