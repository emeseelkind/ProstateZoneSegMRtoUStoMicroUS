"""Stage 1, first pass: fit a single global affine transform MRI-space ->
US-space directly from TCIA's own biopsy tip/base point correspondences
(biopsy.xlsx), rather than image-based deformable registration.

Why start here (not demons/B-spline on the two prostate masks directly):
TCIA already gives real point correspondences in both spaces for every
core (tip AND base), independently measured, not derived from image
content -- a much more direct supervisory signal than matching two
surfaces and hoping the implied correspondence is anatomically right.
This also gives a clean, direct accuracy number (leave-one-core-out
residual in mm) before any mask-warping is involved at all.

If this affine's residual/Dice turns out too coarse (expected: a single
global affine can't capture gland deformation from probe pressure), the
next step is a deformable model on top, driven by the same points, with
this affine as the initialization -- not starting over.
"""
import argparse
import os

import numpy as np

import tcia_loader as tl

COORD_COLS = {
    "tip": {
        "mri": ["Bx Tip X (MRI Coord)", "Bx Tip Y (MRI Coord)", "Bx Tip Z (MRI Coord)"],
        "us": ["Bx Tip X (US Coord)", "Bx Tip Y (US Coord)", "Bx Tip Z (US Coord)"],
    },
    "base": {
        "mri": ["Bx Base X (MRI Coord)", "Bx Base Y (MRI Coord)", "Bx Base Z (MRI Coord)"],
        "us": ["Bx Base X (US Coord)", "Bx Base Y (US Coord)", "Bx Base Z (US Coord)"],
    },
}


def extract_point_pairs(biopsy_df, us_series_uid):
    """Returns (mri_pts [N,3], us_pts [N,3]) from both tip and base columns,
    for rows matching `us_series_uid` and with no missing (-1000) coords."""
    df = biopsy_df[biopsy_df["Series Instance UID (US)"] == us_series_uid]
    mri_pts, us_pts = [], []
    for kind in ("tip", "base"):
        m = df[COORD_COLS[kind]["mri"]].to_numpy(dtype=float)
        u = df[COORD_COLS[kind]["us"]].to_numpy(dtype=float)
        ok = ~np.any((m <= -999) | (u <= -999), axis=1)
        mri_pts.append(m[ok])
        us_pts.append(u[ok])
    return np.concatenate(mri_pts), np.concatenate(us_pts)


def fit_affine(src_pts, dst_pts):
    """Least-squares affine (12 DOF) mapping src -> dst. Returns 4x4."""
    n = src_pts.shape[0]
    A = np.hstack([src_pts, np.ones((n, 1))])  # (n,4)
    # Solve A @ M.T = dst for M (3x4), one linear system per output dim.
    M, *_ = np.linalg.lstsq(A, dst_pts, rcond=None)  # (4,3)
    affine = np.eye(4)
    affine[:3, :] = M.T
    return affine


def apply_affine(affine, pts):
    n = pts.shape[0]
    h = np.hstack([pts, np.ones((n, 1))])
    return (affine @ h.T).T[:, :3]


def leave_one_out_residuals(mri_pts, us_pts):
    residuals = []
    for i in range(len(mri_pts)):
        keep = np.arange(len(mri_pts)) != i
        aff = fit_affine(mri_pts[keep], us_pts[keep])
        pred = apply_affine(aff, mri_pts[i:i + 1])[0]
        residuals.append(np.linalg.norm(pred - us_pts[i]))
    return np.array(residuals)


def dice(a, b):
    inter = np.logical_and(a, b).sum()
    return 2 * inter / (a.sum() + b.sum())


def warp_mr_mask_to_us(mr_mask, mr_affine, us_shape, us_affine, mri_to_us_affine):
    """Resamples `mr_mask` into the US grid: for each US voxel, map its
    physical US coord back through the inverse fitted transform to a
    physical MRI coord, then nearest-neighbor sample the MR mask there."""
    us_to_mri = np.linalg.inv(mri_to_us_affine)
    mri_to_vox = np.linalg.inv(mr_affine)
    frames, rows, cols = us_shape
    ri, ci = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    ri_flat, ci_flat = ri.ravel(), ci.ravel()
    out = np.zeros(us_shape, dtype=bool)
    mr_shape = np.array(mr_mask.shape)
    for f in range(frames):
        idx = np.stack([np.full(ri_flat.shape, f), ri_flat, ci_flat, np.ones(ri_flat.shape)])
        us_phys = us_affine @ idx
        mri_phys = us_to_mri @ us_phys
        mr_vox = np.round((mri_to_vox @ mri_phys)[:3]).astype(int)
        in_bounds = np.all((mr_vox >= 0) & (mr_vox < mr_shape[:, None]), axis=0)
        slice_out = np.zeros(ri_flat.shape, dtype=bool)
        valid = mr_vox[:, in_bounds]
        slice_out[in_bounds] = mr_mask[valid[0], valid[1], valid[2]]
        out[f] = slice_out.reshape(rows, cols)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patient", help="e.g. Prostate-MRI-US-Biopsy-0001")
    ap.add_argument("--mr-series", required=True)
    ap.add_argument("--us-series", required=True)
    args = ap.parse_args()

    biopsy_df = tl.load_biopsy_points(args.patient)
    mri_pts, us_pts = extract_point_pairs(biopsy_df, args.us_series)
    print(f"{len(mri_pts)} tip+base point pairs")

    residuals = leave_one_out_residuals(mri_pts, us_pts)
    print(f"leave-one-out residual (mm): mean={residuals.mean():.2f} "
          f"median={np.median(residuals):.2f} max={residuals.max():.2f}")

    affine = fit_affine(mri_pts, us_pts)
    print("fitted MRI->US affine:\n", affine)

    mr_mask, mr_affine = tl.load_mr_mask(args.patient, args.mr_series, "Prostate")
    us_arr, us_affine, voxel_size = tl.load_us_volume(args.patient, args.us_series)
    us_mask = tl.load_us_prostate_mask(
        args.patient, args.us_series, us_arr.shape, us_affine, voxel_size
    )
    warped = warp_mr_mask_to_us(mr_mask, mr_affine, us_arr.shape, us_affine, affine)
    d = dice(warped, us_mask)
    print(f"prostate mask Dice (affine-warped MR vs true US STL rasterization): {d:.3f}")

    os.makedirs("outputs/affine_reg", exist_ok=True)
    np.savez(
        f"outputs/affine_reg/{args.patient}_affine_fit.npz",
        affine=affine, residuals=residuals, dice=d,
        warped=warped, us_mask=us_mask, mr_mask=mr_mask,
    )


if __name__ == "__main__":
    main()
