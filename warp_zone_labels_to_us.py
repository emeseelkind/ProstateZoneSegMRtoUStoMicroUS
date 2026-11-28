"""Stage 2(a), step 1: actually warp each patient's MRI-space zone label
volume (from `run_zone_model.py`) into their own 3D US space, using the
already-validated Stage 1 affine (`outputs/affine_reg/{patient}_affine_fit.npz`).

Stage 1's own validation only ever did POINT lookups (transform a single
biopsy coordinate, read off one voxel) -- never produced a full warped
3D volume. This is that missing step, generalizing
`fit_point_affine.warp_mr_mask_to_us` (binary-mask-only) to the 4-class
(+background) uint8 zone label.
"""
import argparse
import os

import numpy as np

import tcia_loader as tl

CLASSES = {1: "peripheral_zone", 2: "transition_zone", 3: "urethra", 4: "anterior_fibromuscular_stroma"}


def warp_zone_label_to_us(zone_label, mr_affine, us_shape, us_affine, mri_to_us_affine):
    """Nearest-neighbor resample of a multi-class MRI-space label volume
    into the US grid -- same per-frame-chunked approach as
    `tcia_loader.load_us_prostate_mask` and
    `fit_point_affine.warp_mr_mask_to_us`, generalized to uint8 labels."""
    us_to_mri = np.linalg.inv(mri_to_us_affine)
    mri_to_vox = np.linalg.inv(mr_affine)
    frames, rows, cols = us_shape
    mr_shape = np.array(zone_label.shape)
    out = np.zeros(us_shape, dtype=np.uint8)
    for f in range(frames):
        ri, ci = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        ri_flat, ci_flat = ri.ravel(), ci.ravel()
        idx = np.stack([np.full(ri_flat.shape, f), ri_flat, ci_flat, np.ones(ri_flat.shape)])
        us_phys = us_affine @ idx
        mri_phys = us_to_mri @ us_phys
        mr_vox = np.round((mri_to_vox @ mri_phys)[:3]).astype(int)
        in_bounds = np.all((mr_vox >= 0) & (mr_vox < mr_shape[:, None]), axis=0)
        slice_out = np.zeros(ri_flat.shape, dtype=np.uint8)
        valid = mr_vox[:, in_bounds]
        slice_out[in_bounds] = zone_label[valid[0], valid[1], valid[2]]
        out[f] = slice_out.reshape(rows, cols)
    return out


def run_patient(patient_id):
    zone_data = np.load(f"outputs/zone_label_mri/{patient_id}_zone_label.npz")
    zone_label, mr_affine = zone_data["zone_label"], zone_data["affine"]

    affine_fit = np.load(f"outputs/affine_reg/{patient_id}_affine_fit.npz")
    mri_to_us_affine = affine_fit["affine"]

    df = tl.load_biopsy_points(patient_id)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    us_arr, us_affine, _ = tl.load_us_volume(patient_id, us_series)

    zone_label_us = warp_zone_label_to_us(
        zone_label, mr_affine, us_arr.shape, us_affine, mri_to_us_affine
    )
    os.makedirs("outputs/zone_label_us", exist_ok=True)
    np.savez(f"outputs/zone_label_us/{patient_id}_zone_label_us.npz", zone_label_us=zone_label_us, us_affine=us_affine)
    return zone_label_us, us_arr, us_affine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patient")
    args = ap.parse_args()
    zone_label_us, us_arr, us_affine = run_patient(args.patient)
    for class_id, name in CLASSES.items():
        print(f"{name:32s} n_voxels={int((zone_label_us == class_id).sum())}")
    print(f"saved outputs/zone_label_us/{args.patient}_zone_label_us.npz")


if __name__ == "__main__":
    main()
