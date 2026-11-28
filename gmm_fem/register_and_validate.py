"""Phase 1 GMM-FEM (SSM-only, no FEM term) per-patient MR->US registration
and validation -- SEPARATE pipeline from the original Stage 1
(fit_point_affine.py). Imports only read-only helpers from it
(apply_affine, warp_mr_mask_to_us, dice) -- never writes to its outputs,
never calls fit_affine/leave_one_out_residuals (its registration logic).

For each of the original 30 Stage-1 validation patients:
  1. Extract this patient's own MR gland surface and US gland surface
     (marching cubes + surface sampling, same as ssm_build.py).
  2. Fit the population SSM (outputs/gmm_fem/ssm.npz) independently to EACH
     surface: a rigid pre-registration (pycpd.RigidRegistration, itself a
     GMM/CPD-based method) followed by the paper's GMM-ASM shape-parameter
     refinement (Rasoulian et al. 2012, Section II-A3, Eq. 10-16 --
     implemented directly from the paper's closed-form update, not a
     reimplementation shortcut). This gives the SAME M template points
     posed in the patient's own MR physical space AND independently in
     their own US physical space.
  3. Because both fits share the same template point index m=1..M, this
     gives M dense point correspondences between MR and US space for this
     patient (vs. the original's 10-40 sparse biopsy points) -- fit a
     single RIGID transform (Kabsch, closed-form) between them. This is
     the patient's final MR->US registration.
  4. Validate exactly as Stage 1 did: Dice (warped MR mask vs. true US
     mask) and point residual, but using ALL of this patient's biopsy tip/
     base points as a held-out test (not leave-one-out -- none of them
     were used to fit this transform at all, so this is a strictly
     stronger test than Stage 1's LOO, which still trains on n-1 points
     each time; noted explicitly, not glossed over, since it changes what
     the two residual numbers actually mean).

Honest, flagged simplification: Rasoulian et al.'s Eq. 10-16 as written has
no explicit rigid-pose term (the shape-only parameters b are fit assuming
the target is already roughly posed in the model's frame) -- standard ASM
practice handles this with a separate initial pose step, which the paper
doesn't spell out in the equations shown. This adds that pose step via
pycpd's own CPD-rigid implementation, consistent with the paper's own
reliance on CPD elsewhere, rather than inventing an unrelated method.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import trimesh
from pycpd import RigidRegistration
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tcia_loader as tl  # noqa: E402
from fit_point_affine import apply_affine, dice, extract_point_pairs, warp_mr_mask_to_us  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), "outputs", "gmm_fem")


def mask_to_surface_points(mask, affine, n_points=1000):
    verts, faces, *_ = marching_cubes(mask.astype(np.uint8), level=0.5)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    pts_vox, _ = trimesh.sample.sample_surface(mesh, n_points)
    pts_vox_h = np.hstack([pts_vox, np.ones((len(pts_vox), 1))])
    return (affine @ pts_vox_h.T).T[:, :3]


def kabsch_rigid(src, dst):
    """Closed-form rigid (R,t) mapping src -> dst, index-corresponded points.
    Returns a 4x4 homogeneous matrix, same convention as fit_point_affine's
    affine (so `apply_affine`/`warp_mr_mask_to_us` work unchanged)."""
    src_c = src - src.mean(axis=0)
    dst_c = dst - dst.mean(axis=0)
    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = dst.mean(axis=0) - R @ src.mean(axis=0)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def fit_ssm_to_surface(mean_shape, modes, eigenvalues, target_pts, mu=1.0,
                        n_iters=15, sigma_decay=0.9):
    """Rigid pre-registration (CPD-rigid) + GMM-ASM shape refinement
    (Rasoulian et al. 2012, Eq. 10-16) of the SSM onto `target_pts`.
    Returns the fitted instance (M,3) in target_pts's own coordinate frame.
    """
    # Step 1: rigid pre-pose via CPD-rigid (pycpd), Y=moving(mean shape), X=fixed(target)
    reg = RigidRegistration(X=target_pts, Y=mean_shape)
    reg.register()
    R, t, s = reg.R, reg.t, reg.s
    Z_rigid = s * (mean_shape @ R) + t
    # modes are displacement directions -> rotate+scale (no translation)
    M_pts = mean_shape.shape[0]
    modes_rigid = np.zeros_like(modes)
    for c in range(modes.shape[1]):
        disp = modes[:, c].reshape(M_pts, 3)
        modes_rigid[:, c] = (s * (disp @ R)).reshape(-1)

    # Step 2: GMM-ASM shape-parameter refinement (Eq. 10-16), target already
    # roughly posed via Step 1.
    c = modes.shape[1]
    Lambda = np.diag(1.0 / np.maximum(eigenvalues, 1e-8))
    psi = [modes_rigid[3 * m:3 * m + 3, :] for m in range(M_pts)]  # each (3,c)
    Z_tilde = Z_rigid.copy()
    dists = np.linalg.norm(target_pts[:, None, :] - target_pts[None, :, :], axis=-1)
    sigma2 = (np.partition(dists, 1, axis=1)[:, 1].mean()) ** 2 * 4  # init scale from data
    b = np.zeros(c)
    for _ in range(n_iters):
        d2 = np.sum((target_pts[None, :, :] - Z_tilde[:, None, :]) ** 2, axis=-1)  # (M,N)
        P = np.exp(-0.5 * d2 / sigma2)
        P = P / np.maximum(P.sum(axis=0, keepdims=True), 1e-12)  # P(z_m|t_n), normalized over m
        Ups = mu * Lambda
        Gam = np.zeros(c)
        for m in range(M_pts):
            w = P[m]  # (N,)
            Ups = Ups + (w.sum()) * (psi[m].T @ psi[m])
            Gam = Gam + psi[m].T @ (target_pts.T @ w) - (w.sum()) * (Z_rigid[m] @ psi[m])
        b = np.linalg.solve(Ups, Gam)
        sigma2 = max(sigma2 * sigma_decay, 1e-4)
        Z_tilde = Z_rigid + np.stack([psi[m] @ b for m in range(M_pts)])
    return Z_tilde


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-points-per-shape", type=int, default=1000)
    ap.add_argument("--patients", nargs="*", default=None, help="subset for smoke testing")
    args = ap.parse_args()

    ssm = np.load(os.path.join(OUT_DIR, "ssm.npz"))
    Z, modes, eigvals = ssm["mean_shape"], ssm["modes"], ssm["eigenvalues"]
    print(f"loaded SSM: mean_shape {Z.shape}, {modes.shape[1]} modes, "
          f"built from {len(ssm['used_patients'])} patients")

    val_patients = args.patients or json.load(open(os.path.join(HERE, "val_patients.json")))
    rows = []
    for pid in val_patients:
        try:
            df = tl.load_biopsy_points(pid)
            us_series = df["Series Instance UID (US)"].value_counts().idxmax()
            mr_series = df.loc[df["Series Instance UID (US)"] == us_series,
                                "Series Instance UID (MRI)"].dropna().unique()[0]

            mr_mask, mr_affine = tl.load_mr_mask(pid, mr_series, "Prostate")
            us_arr, us_affine, voxel_size = tl.load_us_volume(pid, us_series)
            us_mask = tl.load_us_prostate_mask(pid, us_series, us_arr.shape, us_affine, voxel_size)

            mr_surface = mask_to_surface_points(mr_mask, mr_affine, args.n_points_per_shape)
            us_surface = mask_to_surface_points(us_mask, us_affine, args.n_points_per_shape)

            Z_mr = fit_ssm_to_surface(Z, modes, eigvals, mr_surface)
            Z_us = fit_ssm_to_surface(Z, modes, eigvals, us_surface)
            mri_to_us = kabsch_rigid(Z_mr, Z_us)

            warped = warp_mr_mask_to_us(mr_mask, mr_affine, us_arr.shape, us_affine, mri_to_us)
            d = dice(warped, us_mask)

            mri_pts, us_pts = extract_point_pairs(df, us_series)
            pred_us_pts = apply_affine(mri_to_us, mri_pts)
            residuals = np.linalg.norm(pred_us_pts - us_pts, axis=1)

            rows.append({"patient": pid, "status": "ok", "dice": d,
                         "n_biopsy_points": len(mri_pts),
                         "resid_mean_mm": residuals.mean(), "resid_median_mm": np.median(residuals),
                         "resid_max_mm": residuals.max()})
            print(f"{pid}: Dice={d:.3f} resid_mean={residuals.mean():.2f}mm "
                  f"(n={len(mri_pts)} biopsy pts, all held out)", flush=True)
        except Exception as e:
            rows.append({"patient": pid, "status": f"FAILED: {e}"})
            print(f"{pid}: FAILED: {e}", flush=True)

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "gmm_fem_summary.csv")
    out_df.to_csv(out_path, index=False)
    ok = out_df[out_df["status"] == "ok"]
    print(f"\n{len(ok)}/{len(out_df)} patients succeeded -> saved {out_path}")
    if len(ok):
        print(f"Dice: mean={ok['dice'].mean():.3f} std={ok['dice'].std():.3f}")
        print(f"Residual (mm): mean={ok['resid_mean_mm'].mean():.2f} "
              f"median={ok['resid_mean_mm'].median():.2f}")


if __name__ == "__main__":
    main()
