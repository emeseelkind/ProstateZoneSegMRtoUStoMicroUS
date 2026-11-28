"""Track A (US-multiGradICON reproduction, d'Albenzio/Gabi et al. 2026,
`papers/Global_to_Local_Registration_Gabi.pdf`), section 2.1: per-case
rigid surface-based initialization (PCA + ICP) of the MR gland surface onto
the US gland surface, BEFORE any deformable network sees the pair --
exactly the paper's own stated reason for this step (direct deformable
registration is unreliable across the large initial MR/US pose difference).

Deliberately separate from `gmm_fem`'s own rigid step
(`register_and_validate.py`'s SSM+Kabsch): this is a plain per-case
PCA+ICP on that case's own two surfaces, no population shape model at all,
faithfully reproducing the paper's method 1:1 rather than reusing
`gmm_fem`'s machinery.

For each case: fits T_rigid (paper Eq. 1, x_US = R @ x_MR + t), then
resamples that case's own MR image + gland mask onto the US volume's grid
through it (paper Eq. 2) via SimpleITK, so the output pair is ready to feed
straight into `unigradicon-finetune`/`unigradicon-register` (Dice loss
needs image+segmentation on the same grid per its own README).

Output per case: outputs/unigradicon_data/<split>/mr_prerigid_images/<case>.nii.gz,
outputs/unigradicon_data/<split>/mr_prerigid_masks/<case>.nii.gz (0/1 gland),
outputs/unigradicon_data/<split>/rigid_transforms/<case>.npz (T_rigid 4x4,
forward MR->US, physical mm -- kept for composing with the later deformable
transform when computing TRE).
"""
import argparse
import os
import sys

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

sitk.ProcessObject.SetGlobalWarningDisplay(False)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "gmm_fem"))
from ssm_build import mask_to_surface_points  # noqa: E402

sys.path.insert(0, PROJECT_ROOT)
import muregpro_loader as ml  # noqa: E402

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "unigradicon_data")

# The 4 proper-rotation (det=+1) diagonal sign configurations: identity, and
# flipping each pair of axes (flipping all 3 or just 1 axis gives det=-1,
# an improper reflection -- excluded, matching the paper's own statement
# "four valid sign configurations that preserve orientation").
SIGN_CONFIGS = [
    np.diag([1, 1, 1]),
    np.diag([1, -1, -1]),
    np.diag([-1, 1, -1]),
    np.diag([-1, -1, 1]),
]


def symmetric_surface_distance(src, dst):
    """Mean of (nearest dst for each src) and (nearest src for each dst) --
    the paper's own metric description for this selection step."""
    tree_dst = cKDTree(dst)
    tree_src = cKDTree(src)
    d1, _ = tree_dst.query(src)
    d2, _ = tree_src.query(dst)
    return 0.5 * (d1.mean() + d2.mean())


def pca_init(src, dst):
    """Paper section 2.1: PCA-based rigid init. Returns (R,t) with
    x_dst = R @ x_src + t, forward convention."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_s, dst - mu_d

    def pca_basis(pts_c):
        cov = (pts_c.T @ pts_c) / len(pts_c)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        U = eigvecs[:, order]
        if np.linalg.det(U) < 0:  # force right-handed basis
            U[:, -1] *= -1
        return U

    U_s, U_d = pca_basis(src_c), pca_basis(dst_c)

    best = None
    for D in SIGN_CONFIGS:
        R = U_d @ D @ U_s.T
        t = mu_d - R @ mu_s
        dist = symmetric_surface_distance((R @ src.T).T + t, dst)
        if best is None or dist < best[0]:
            best = (dist, R, t)
    _, R, t = best
    return R, t


def icp_refine(src, dst, R, t, n_iters=30, tol=1e-5):
    """Standard point-to-point ICP: alternate nearest-neighbor
    correspondence (src->dst) and closed-form Kabsch update, starting from
    the PCA init."""
    tree_dst = cKDTree(dst)
    cur = (R @ src.T).T + t
    for _ in range(n_iters):
        _, idx = tree_dst.query(cur)
        matched = dst[idx]
        src_c, dst_c = src - src.mean(axis=0), matched - matched.mean(axis=0)
        H = src_c.T @ dst_c
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1, 1, d])
        R_new = Vt.T @ D @ U.T
        t_new = matched.mean(axis=0) - R_new @ src.mean(axis=0)
        new = (R_new @ src.T).T + t_new
        shift = np.linalg.norm(new - cur, axis=1).mean()
        R, t, cur = R_new, t_new, new
        if shift < tol:
            break
    return R, t


def fit_rigid(mr_surface, us_surface):
    R0, t0 = pca_init(mr_surface, us_surface)
    R, t = icp_refine(mr_surface, us_surface, R0, t0)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def resample_case(case_id, split, n_points=2000):
    mr_arr, mr_img, mr_affine = ml.load_image(case_id, split, "mr_images")
    us_arr, us_img, us_affine = ml.load_image(case_id, split, "us_images")
    mr_mask, _ = ml.gland_mask(case_id, split, "mr")
    us_mask, _ = ml.gland_mask(case_id, split, "us")

    mr_surface = mask_to_surface_points(mr_mask, mr_affine, n_points=n_points)
    us_surface = mask_to_surface_points(us_mask, us_affine, n_points=n_points)
    T = fit_rigid(mr_surface, us_surface)  # x_US = R @ x_MR + t
    R, t = T[:3, :3], T[:3, 3]

    # sitk.Resample needs the transform mapping FIXED (US) physical point ->
    # MOVING (MR) physical point, i.e. the inverse: x_MR = R^T @ (x_US - t).
    inv = sitk.AffineTransform(3)
    inv.SetMatrix(R.T.flatten())
    inv.SetTranslation(-(R.T @ t))

    mr_img_f32 = sitk.Cast(mr_img, sitk.sitkFloat32)
    warped_img = sitk.Resample(mr_img_f32, us_img, inv, sitk.sitkLinear, 0.0)

    mask_img = sitk.GetImageFromArray(mr_mask.astype(np.uint8))
    mask_img.CopyInformation(mr_img)
    warped_mask = sitk.Resample(mask_img, us_img, inv, sitk.sitkNearestNeighbor, 0)

    for sub in ("mr_prerigid_images", "mr_prerigid_masks", "rigid_transforms"):
        os.makedirs(os.path.join(OUT_DIR, split, sub), exist_ok=True)
    sitk.WriteImage(warped_img, os.path.join(OUT_DIR, split, "mr_prerigid_images", f"{case_id}.nii.gz"))
    sitk.WriteImage(warped_mask, os.path.join(OUT_DIR, split, "mr_prerigid_masks", f"{case_id}.nii.gz"))
    np.savez(os.path.join(OUT_DIR, split, "rigid_transforms", f"{case_id}.npz"), T_mr_to_us=T)

    dice = 2 * np.logical_and(sitk.GetArrayFromImage(warped_mask) > 0, us_mask).sum() / (
        (sitk.GetArrayFromImage(warped_mask) > 0).sum() + us_mask.sum()
    )
    return dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--cases", nargs="*", default=None, help="subset for smoke testing")
    args = ap.parse_args()

    for split in args.splits:
        cases = args.cases or ml.list_cases(split)
        print(f"=== {split}: {len(cases)} cases ===", flush=True)
        dices = []
        for case_id in cases:
            try:
                d = resample_case(case_id, split)
                dices.append(d)
                print(f"{case_id}: rigid PCA+ICP Dice (gland mask) = {d:.3f}", flush=True)
            except Exception as e:
                print(f"{case_id}: FAILED: {e}", flush=True)
        if dices:
            print(f"{split}: mean rigid Dice = {np.mean(dices):.3f} (n={len(dices)})")


if __name__ == "__main__":
    main()
