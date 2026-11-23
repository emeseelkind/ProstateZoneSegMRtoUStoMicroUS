"""Two more image-processing attempts at the microUS<->TRUS domain gap,
on top of resolution_match.py's frequency-based blur -- targeting
APPEARANCE (brightness-vs-depth, overall contrast distribution) rather
than resolution:

1. Depth-dependent gain (TGC) matching: real B-mode systems apply their
   own time-gain-compensation curve, which differs by device/preset.
   Estimates the real average row-wise (depth-wise) brightness profile
   from (a) a sample of the TRUS training slices
   (`outputs/us_slices_dataset/`, native frame-axis -- these retain a
   true depth axis along `row`, per `tcia_loader`'s own README note that
   the probe sits at the top of each frame; row-axis-SLICED data does
   NOT have this -- that axis is fixed per training image there, not
   varying -- so it is deliberately NOT used as the depth reference
   here) and (b) a sample of real UA sweep frames
   (`outputs/microus_ssl_pngs/`), both resampled onto a common physical
   depth axis (TRUS voxel size 0.178mm/row; UA pixelsPerMm from its own
   acquisition_metadata.json). The per-row ratio TRUS/UA is the
   correction applied to a new UA frame.

2. Histogram matching: after gain correction, remaps the UA frame's
   intensity histogram to match the POOLED histogram of the same TRUS
   sample (manual CDF-matching via numpy -- skimage isn't installed in
   this env, and this is a ~10-line implementation, not worth adding a
   dependency for).

Only tested on ONE case first (not the full batch) to see the effect
before committing to a larger comparison run.
"""
import argparse
import glob
import json
import os
import random

import numpy as np
from PIL import Image

TRUS_DATASET_DIR = "outputs/us_slices_dataset"
TRUS_VOXEL_SIZE_MM = 0.178
UA_SSL_PNGS_DIR = "outputs/microus_ssl_pngs"
CAPSULE_ROOT = "/project/6106383/shared/UA_annotated_capsule_v0"
UA_PIXELS_PER_MM = 29.7743055555556  # UA_annotated_capsule_v0's own acquisition_metadata.json


def trus_reference_profile_and_hist(n_sample=300, seed=0):
    """Different TCIA patients' US volumes have different native grid
    shapes (checked directly: (360,360), (352,352), (436,436), ... across
    a 300-file sample) -- i.e. different voxel sizes, not just patient
    0001's confirmed 0.178mm, which was never re-verified per-patient.
    Rather than reload each one's real voxel size from DICOM just for
    this approximate correction, restrict to the (360,360) shape bucket
    only -- confirmed to be 0.178mm/row for patient 0001, and shape alone
    is a enough to group same-voxel-size volumes together (this cluster's
    Artemis reconstructions use a small fixed set of grid sizes, not
    continuously varying ones)."""
    files = sorted(glob.glob(os.path.join(TRUS_DATASET_DIR, "*.npz")))
    rng = random.Random(seed)
    rng.shuffle(files)
    row_sums, row_counts, all_pixels = None, None, []
    n_used = 0
    for f in files:
        img = np.load(f)["image"]
        if img.shape != (360, 360):
            continue
        img = img.astype(np.float32)
        if row_sums is None:
            row_sums = np.zeros(img.shape[0])
            row_counts = np.zeros(img.shape[0])
        row_sums += img.mean(axis=1)
        row_counts += 1
        all_pixels.append(img.astype(np.uint8).ravel())
        n_used += 1
        if n_used >= n_sample:
            break
    print(f"TRUS reference built from {n_used} (360,360)-shaped slices (voxel size 0.178mm/row)")
    profile = row_sums / np.maximum(row_counts, 1)  # length 360, depth = row * 0.178mm
    pooled_hist = np.concatenate(all_pixels)
    return profile, pooled_hist


def ua_reference_profile(n_sample=300, seed=0):
    files = sorted(glob.glob(os.path.join(UA_SSL_PNGS_DIR, "**", "*.png"), recursive=True))
    rng = random.Random(seed)
    files = rng.sample(files, min(n_sample, len(files)))
    row_sums, row_counts = None, None
    for f in files:
        img = np.array(Image.open(f).convert("L")).astype(np.float32)
        if row_sums is None:
            row_sums = np.zeros(img.shape[0])
            row_counts = np.zeros(img.shape[0])
        row_sums += img.mean(axis=1)
        row_counts += 1
    return row_sums / np.maximum(row_counts, 1)  # length = native UA row count, depth = row / pixels_per_mm


def build_gain_curve(trus_profile, ua_profile, ua_n_rows, clip=(0.2, 5.0)):
    trus_depth_mm = np.arange(len(trus_profile)) * TRUS_VOXEL_SIZE_MM
    ua_depth_mm = np.arange(ua_n_rows) / UA_PIXELS_PER_MM
    trus_at_ua_depth = np.interp(ua_depth_mm, trus_depth_mm, trus_profile)
    gain = trus_at_ua_depth / np.maximum(ua_profile, 1.0)
    return np.clip(gain, *clip)


def apply_gain(img, gain_curve):
    return np.clip(img.astype(np.float32) * gain_curve[:, None], 0, 255)


def match_histogram(source, reference_pixels):
    """Manual CDF-matching histogram specification (no skimage dependency)."""
    src_shape = source.shape
    src = source.ravel()
    src_vals, bin_idx, src_counts = np.unique(src, return_inverse=True, return_counts=True)
    src_cdf = np.cumsum(src_counts).astype(np.float64)
    src_cdf /= src_cdf[-1]

    ref_vals, ref_counts = np.unique(reference_pixels, return_counts=True)
    ref_cdf = np.cumsum(ref_counts).astype(np.float64)
    ref_cdf /= ref_cdf[-1]

    interp_vals = np.interp(src_cdf, ref_cdf, ref_vals)
    return interp_vals[bin_idx].reshape(src_shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", default="UA-003-005", nargs="?")
    ap.add_argument("--out-dir", default="outputs/gain_hist_match")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("computing TRUS reference profile + histogram...")
    trus_profile, trus_hist = trus_reference_profile_and_hist()
    print("computing UA reference profile...")
    ua_profile = ua_reference_profile()

    raw = np.load(os.path.join(CAPSULE_ROOT, args.case, "cine_loop", "cine_loop.npy"))[0].astype(np.float32)
    gain_curve = build_gain_curve(trus_profile, ua_profile, raw.shape[0])

    gain_only = apply_gain(raw, gain_curve)
    gain_and_hist = match_histogram(gain_only.astype(np.uint8), trus_hist)

    np.savez(os.path.join(args.out_dir, f"{args.case}_variants.npz"),
             raw=raw.astype(np.uint8), gain_only=gain_only.astype(np.uint8),
             gain_and_hist=gain_and_hist.astype(np.uint8), gain_curve=gain_curve)
    print(f"gain curve range: {gain_curve.min():.2f}-{gain_curve.max():.2f}")
    print(f"saved {args.out_dir}/{args.case}_variants.npz")


if __name__ == "__main__":
    main()
