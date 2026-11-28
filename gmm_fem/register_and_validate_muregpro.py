"""Validates the mu-RegPro-trained SSM (`ssm_build_muregpro.py`'s
ssm_muregpro.npz) on mu-RegPro's own 8 held-out val cases, against the real
MR/US landmark pairs extracted by `extract_muregpro_landmarks.py` --
replacing TCIA's biopsy-position points with genuine paired landmarks that
weren't used to fit anything here (same "fully held out" standard as the
original TCIA `register_and_validate.py`).

Reuses `register_and_validate.py`'s dataset-agnostic fitting logic
(`fit_ssm_to_surface`, `kabsch_rigid`) and `ssm_build.py`'s
`mask_to_surface_points` unchanged; only data loading (mu-RegPro, not TCIA)
and validation (real landmarks, not biopsy points) are new.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from register_and_validate import fit_ssm_to_surface, kabsch_rigid  # noqa: E402
from ssm_build import mask_to_surface_points  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import muregpro_loader as ml  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), "outputs", "gmm_fem")
LANDMARKS_CSV = os.path.join(os.path.dirname(HERE), "outputs", "muregpro_landmarks.csv")


def apply_affine(affine, pts):
    h = np.hstack([pts, np.ones((len(pts), 1))])
    return (affine @ h.T).T[:, :3]


def dice(a, b):
    inter = np.logical_and(a, b).sum()
    return 2 * inter / (a.sum() + b.sum())


def warp_mask_nearest(mask, src_affine, dst_shape, dst_affine, src_to_dst_affine):
    """Resamples `mask` (defined on src_affine's grid) into dst_affine's
    grid via nearest-neighbor, going through src_to_dst_affine -- same
    convention as fit_point_affine.warp_mr_mask_to_us, generalized to a
    direct per-point loop since mu-RegPro's volumes are small (~1-2M
    voxels) and axis-aligned, unlike TCIA's larger clinical US volumes."""
    dst_to_src = np.linalg.inv(src_to_dst_affine)
    phys_to_src_vox = np.linalg.inv(src_affine)
    z, y, x = np.meshgrid(*[np.arange(s) for s in dst_shape], indexing="ij")
    idx_xyz = np.stack([x.ravel(), y.ravel(), z.ravel(), np.ones(x.size)])  # ITK order
    dst_phys = dst_affine @ idx_xyz
    src_phys = dst_to_src @ dst_phys
    src_vox_xyz = np.round((phys_to_src_vox @ src_phys)[:3]).astype(int)
    src_shape_xyz = np.array(mask.shape)[::-1]  # mask is (Z,Y,X) -> shape in (X,Y,Z)
    in_bounds = np.all((src_vox_xyz >= 0) & (src_vox_xyz < src_shape_xyz[:, None]), axis=0)
    out = np.zeros(x.size, dtype=bool)
    valid = src_vox_xyz[:, in_bounds]
    out[in_bounds] = mask[valid[2], valid[1], valid[0]]  # back to (Z,Y,X) indexing
    return out.reshape(dst_shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-points-per-shape", type=int, default=1000)
    ap.add_argument("--ssm-path", default=os.path.join(OUT_DIR, "ssm_muregpro.npz"))
    ap.add_argument("--cases", nargs="*", default=None, help="subset for smoke testing")
    args = ap.parse_args()

    ssm = np.load(args.ssm_path)
    Z, modes, eigvals = ssm["mean_shape"], ssm["modes"], ssm["eigenvalues"]
    print(f"loaded SSM: mean_shape {Z.shape}, {modes.shape[1]} modes, "
          f"built from {len(ssm['used_patients'])} cases")

    landmarks = pd.read_csv(LANDMARKS_CSV)
    val_cases = args.cases or ml.list_cases("val")

    rows = []
    for case_id in val_cases:
        try:
            mr_mask, mr_affine = ml.gland_mask(case_id, "val", "mr")
            us_mask, us_affine = ml.gland_mask(case_id, "val", "us")

            mr_surface = mask_to_surface_points(mr_mask, mr_affine, args.n_points_per_shape)
            us_surface = mask_to_surface_points(us_mask, us_affine, args.n_points_per_shape)

            Z_mr = fit_ssm_to_surface(Z, modes, eigvals, mr_surface)
            Z_us = fit_ssm_to_surface(Z, modes, eigvals, us_surface)
            mri_to_us = kabsch_rigid(Z_mr, Z_us)

            warped = warp_mask_nearest(mr_mask, mr_affine, us_mask.shape, us_affine, mri_to_us)
            d = dice(warped, us_mask)

            case_lm = landmarks[landmarks["case_id"] == case_id]
            mri_pts = case_lm[["mr_x", "mr_y", "mr_z"]].to_numpy()
            us_pts = case_lm[["us_x", "us_y", "us_z"]].to_numpy()
            pred_us_pts = apply_affine(mri_to_us, mri_pts)
            residuals = np.linalg.norm(pred_us_pts - us_pts, axis=1)

            rows.append({"case": case_id, "status": "ok", "dice": d,
                         "n_landmarks": len(mri_pts),
                         "resid_mean_mm": residuals.mean(), "resid_median_mm": np.median(residuals),
                         "resid_max_mm": residuals.max()})
            print(f"{case_id}: Dice={d:.3f} resid_mean={residuals.mean():.2f}mm "
                  f"(n={len(mri_pts)} real landmarks, all held out)", flush=True)
        except Exception as e:
            rows.append({"case": case_id, "status": f"FAILED: {e}"})
            print(f"{case_id}: FAILED: {e}", flush=True)

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "gmm_fem_muregpro_summary.csv")
    out_df.to_csv(out_path, index=False)
    ok = out_df[out_df["status"] == "ok"]
    print(f"\n{len(ok)}/{len(out_df)} cases succeeded -> saved {out_path}")
    if len(ok):
        print(f"Dice: mean={ok['dice'].mean():.3f} std={ok['dice'].std():.3f}")
        print(f"Residual (mm): mean={ok['resid_mean_mm'].mean():.2f} "
              f"median={ok['resid_mean_mm'].median():.2f}")


if __name__ == "__main__":
    main()
