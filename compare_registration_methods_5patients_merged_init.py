"""Tests one specific hypothesis about combining PCA+ICP and SSM+FEM,
rather than blending their outputs: `fit_ssm_to_surface`'s own Step 1
(`register_and_validate.py`) poses the population mean shape onto the
patient using CPD-rigid (`pycpd.RigidRegistration`) BEFORE the Rasoulian
et al. 2012 shape-refinement step ever runs. If that initial pose is bad,
shape refinement is stuck optimizing around a bad starting point -- and
Gabi et al.'s PCA+ICP (`unigradicon_muregpro/rigid_init.py`) is a
different, often more robust, way to get that same initial rigid pose.

This script reruns `compare_registration_methods_5patients.py`'s pipeline
on the same 5 TCIA patients, computing Phase 1 (SSM-only) and Phase 2
(SSM+FEM) TWICE per patient: once with the original CPD-rigid init
(`fit_ssm_to_surface`, unchanged), once with PCA+ICP swapped in as the
init (`fit_ssm_to_surface_pcaicp_init`, defined here -- Step 2's GMM-ASM
shape-refinement EM loop is copied verbatim, unchanged, from
`register_and_validate.fit_ssm_to_surface`; only Step 1 differs). Also
recomputes the standalone PCA+ICP method fresh in the same run, as a
reference anchor, rather than reusing `comparison_summary.csv`'s numbers
from a different random surface-sampling draw.

Honest simplification: PCA+ICP doesn't estimate a scale factor (unlike
pycpd's CPD-rigid, which fits R, t AND a scale s) -- deliberately, to
isolate the ONE change this hypothesis is about (the rigid pose/rotation
estimate itself), not conflate it with a second change (whether to allow
scale at all). Both are in the same physical mm units already, so this
is not expected to matter, but is flagged rather than silently assumed.
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "gmm_fem"))
from fem import build_stiffness_matrix  # noqa: E402
from register_and_validate import fit_ssm_to_surface, kabsch_rigid  # noqa: E402
from ssm_build import mask_to_surface_points  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "unigradicon_muregpro"))
from rigid_init import fit_rigid  # noqa: E402

sys.path.insert(0, HERE)
import tcia_loader as tl  # noqa: E402
from fit_point_affine import dice, extract_point_pairs, warp_mr_mask_to_us  # noqa: E402
from run_zone_model import normalize_image  # noqa: E402

PATIENTS = [
    "Prostate-MRI-US-Biopsy-0001",
    "Prostate-MRI-US-Biopsy-0002",
    "Prostate-MRI-US-Biopsy-0003",
    "Prostate-MRI-US-Biopsy-0005",
    "Prostate-MRI-US-Biopsy-0006",
]
OUT_DIR = os.path.join(HERE, "outputs", "registration_method_comparison_merged_init")


def fit_ssm_to_surface_pcaicp_init(mean_shape, modes, eigenvalues, target_pts,
                                    mu=1.0, n_iters=15, sigma_decay=0.9):
    """Same as register_and_validate.fit_ssm_to_surface, except Step 1
    (rigid pre-pose) uses PCA+ICP (rigid_init.fit_rigid) instead of
    CPD-rigid (pycpd.RigidRegistration) -- no scale factor (see module
    docstring). Step 2 (GMM-ASM shape refinement, Eq. 10-16) is copied
    verbatim, unchanged."""
    T = fit_rigid(mean_shape, target_pts)  # x_target = R @ x_mean + t
    R, t = T[:3, :3], T[:3, 3]
    Z_rigid = (mean_shape @ R.T) + t
    M_pts = mean_shape.shape[0]
    modes_rigid = np.zeros_like(modes)
    for c in range(modes.shape[1]):
        disp = modes[:, c].reshape(M_pts, 3)
        modes_rigid[:, c] = (disp @ R.T).reshape(-1)

    # --- Step 2: GMM-ASM shape-parameter refinement (Eq. 10-16), verbatim ---
    c = modes.shape[1]
    Lambda = np.diag(1.0 / np.maximum(eigenvalues, 1e-8))
    psi = [modes_rigid[3 * m:3 * m + 3, :] for m in range(M_pts)]
    Z_tilde = Z_rigid.copy()
    dists = np.linalg.norm(target_pts[:, None, :] - target_pts[None, :, :], axis=-1)
    sigma2 = (np.partition(dists, 1, axis=1)[:, 1].mean()) ** 2 * 4
    b = np.zeros(c)
    for _ in range(n_iters):
        d2 = np.sum((target_pts[None, :, :] - Z_tilde[:, None, :]) ** 2, axis=-1)
        P = np.exp(-0.5 * d2 / sigma2)
        P = P / np.maximum(P.sum(axis=0, keepdims=True), 1e-12)
        Ups = mu * Lambda
        Gam = np.zeros(c)
        for m in range(M_pts):
            w = P[m]
            Ups = Ups + (w.sum()) * (psi[m].T @ psi[m])
            Gam = Gam + psi[m].T @ (target_pts.T @ w) - (w.sum()) * (Z_rigid[m] @ psi[m])
        b = np.linalg.solve(Ups, Gam)
        sigma2 = max(sigma2 * sigma_decay, 1e-4)
        Z_tilde = Z_rigid + np.stack([psi[m] @ b for m in range(M_pts)])
    return Z_tilde


def fem_refine(Z_base, X_obs, K, beta=10.0, n_iters=15):
    """Same as compare_registration_methods_5patients.py's fem_refine."""
    M = len(Z_base)
    u = np.zeros_like(Z_base)
    d2_init = np.sum((X_obs[None, :, :] - Z_base[:, None, :]) ** 2, axis=-1)
    sigma2 = d2_init.mean() / 3.0
    for _ in range(n_iters):
        T = Z_base + u
        d2 = np.sum((X_obs[None, :, :] - T[:, None, :]) ** 2, axis=-1)
        P = np.exp(-0.5 * d2 / sigma2)
        P = P / np.maximum(P.sum(axis=0, keepdims=True), 1e-300)
        w = P.sum(axis=1)
        N_P = P.sum()
        sigma2 = max((P * d2).sum() / (3 * N_P), 1e-6)
        rhs = (P @ X_obs) - w[:, None] * Z_base
        import scipy.sparse as sp
        Gamma = sp.diags(np.repeat(w, 3)) + beta * sigma2 * K
        u = spsolve(Gamma.tocsr(), rhs.ravel()).reshape(M, 3)
    return Z_base + u


def boundary(mask, thickness=2):
    eroded = ndimage.binary_erosion(mask, iterations=thickness)
    return mask & ~eroded


def to_u8(img_float01):
    return (img_float01 * 255).clip(0, 255).astype(np.uint8)


def load_patient(pid):
    df = tl.load_biopsy_points(pid)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    mr_series = df.loc[df["Series Instance UID (US)"] == us_series,
                        "Series Instance UID (MRI)"].dropna().unique()[0]
    mr_mask, mr_affine = tl.load_mr_mask(pid, mr_series, "Prostate")
    us_arr, us_affine, voxel_size = tl.load_us_volume(pid, us_series)
    us_mask = tl.load_us_prostate_mask(pid, us_series, us_arr.shape, us_affine, voxel_size)
    mri_pts, us_pts = extract_point_pairs(df, us_series)
    return dict(df=df, mr_mask=mr_mask, mr_affine=mr_affine, us_arr=us_arr,
                us_affine=us_affine, us_mask=us_mask, mri_pts=mri_pts, us_pts=us_pts)


def run_patient(pid, ssm_Z, ssm_modes, ssm_eigvals, K_fem):
    import time
    t0 = time.time()

    def log(msg):
        print(f"    [{time.time() - t0:6.1f}s] {msg}", flush=True)

    d = load_patient(pid)
    log("patient data loaded")
    mr_mask, mr_affine = d["mr_mask"], d["mr_affine"]
    us_mask, us_affine = d["us_mask"], d["us_affine"]
    mri_pts, us_pts = d["mri_pts"], d["us_pts"]

    mr_surface = mask_to_surface_points(mr_mask, mr_affine, n_points=2000)
    us_surface = mask_to_surface_points(us_mask, us_affine, n_points=2000)
    log("surfaces extracted")

    # --- Reference anchor: standalone PCA+ICP (no SSM at all) ---
    T_gabi = fit_rigid(mr_surface, us_surface)
    warped_gabi = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_gabi)
    d_gabi = dice(warped_gabi, us_mask)
    resid_gabi = np.linalg.norm((T_gabi[:3, :3] @ mri_pts.T).T + T_gabi[:3, 3] - us_pts, axis=1).mean()
    log("reference: standalone PCA+ICP done")

    results = {}
    for tag, fit_fn in [("cpdrigid", fit_ssm_to_surface), ("pcaicp", fit_ssm_to_surface_pcaicp_init)]:
        Z_mr = fit_fn(ssm_Z, ssm_modes, ssm_eigvals, mr_surface)
        Z_us = fit_fn(ssm_Z, ssm_modes, ssm_eigvals, us_surface)
        T_phase1 = kabsch_rigid(Z_mr, Z_us)
        warped_phase1 = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_phase1)
        d_phase1 = dice(warped_phase1, us_mask)
        resid_phase1 = np.linalg.norm(
            (T_phase1[:3, :3] @ mri_pts.T).T + T_phase1[:3, 3] - us_pts, axis=1).mean()
        log(f"[{tag}] phase 1 (SSM-only) done: Dice={d_phase1:.3f}")

        Z_mr_fem = fem_refine(Z_mr, mr_surface, K_fem, beta=10.0)
        Z_us_fem = fem_refine(Z_us, us_surface, K_fem, beta=10.0)
        forward_tps = RBFInterpolator(Z_mr_fem, Z_us_fem, kernel="thin_plate_spline", smoothing=0.1)
        backward_tps = RBFInterpolator(Z_us_fem, Z_mr_fem, kernel="thin_plate_spline", smoothing=0.1)

        def warp_mask_nonrigid(mask, src_affine, dst_shape, dst_affine, backward_fn):
            src_to_vox = np.linalg.inv(src_affine)
            frames, rows, cols = dst_shape
            ri, ci = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
            ri_flat, ci_flat = ri.ravel(), ci.ravel()
            out = np.zeros(dst_shape, dtype=bool)
            src_shape = np.array(mask.shape)
            for f in range(frames):
                idx = np.stack([np.full(ri_flat.shape, f), ri_flat, ci_flat, np.ones(ri_flat.shape)])
                dst_phys = (dst_affine @ idx)[:3].T
                src_phys = backward_fn(dst_phys)
                src_vox_h = np.hstack([src_phys, np.ones((len(src_phys), 1))])
                src_vox = np.round((src_to_vox @ src_vox_h.T)[:3]).astype(int)
                in_bounds = np.all((src_vox >= 0) & (src_vox < src_shape[:, None]), axis=0)
                slice_out = np.zeros(ri_flat.shape, dtype=bool)
                valid = src_vox[:, in_bounds]
                slice_out[in_bounds] = mask[valid[0], valid[1], valid[2]]
                out[f] = slice_out.reshape(rows, cols)
            return out

        warped_fem = warp_mask_nonrigid(mr_mask, mr_affine, us_mask.shape, us_affine, backward_tps)
        d_fem = dice(warped_fem, us_mask)
        pred_us_pts = forward_tps(mri_pts)
        resid_fem = np.linalg.norm(pred_us_pts - us_pts, axis=1).mean()
        log(f"[{tag}] phase 2 (SSM+FEM) done: Dice={d_fem:.3f}")

        results[tag] = dict(dice_phase1=d_phase1, resid_phase1=resid_phase1,
                             dice_phase2=d_fem, resid_phase2=resid_fem,
                             warped_phase1=warped_phase1, warped_phase2=warped_fem)

    row = {
        "patient": pid, "n_biopsy_points": len(mri_pts),
        "dice_gabi_pca_icp": d_gabi, "resid_gabi_mm": resid_gabi,
        "dice_phase1_cpdrigid_init": results["cpdrigid"]["dice_phase1"],
        "resid_phase1_cpdrigid_init_mm": results["cpdrigid"]["resid_phase1"],
        "dice_phase2_cpdrigid_init": results["cpdrigid"]["dice_phase2"],
        "resid_phase2_cpdrigid_init_mm": results["cpdrigid"]["resid_phase2"],
        "dice_phase1_pcaicp_init": results["pcaicp"]["dice_phase1"],
        "resid_phase1_pcaicp_init_mm": results["pcaicp"]["resid_phase1"],
        "dice_phase2_pcaicp_init": results["pcaicp"]["dice_phase2"],
        "resid_phase2_pcaicp_init_mm": results["pcaicp"]["resid_phase2"],
    }
    panels = dict(
        gabi=(warped_gabi, d_gabi),
        phase2_cpdrigid=(results["cpdrigid"]["warped_phase2"], results["cpdrigid"]["dice_phase2"]),
        phase2_pcaicp=(results["pcaicp"]["warped_phase2"], results["pcaicp"]["dice_phase2"]),
    )
    return row, panels, d["us_arr"], us_mask


def save_visual(pid, panels, us_img, us_mask):
    us_z = int(us_mask.reshape(us_mask.shape[0], -1).sum(axis=1).argmax())
    colors = dict(gabi=(0, 200, 255), phase2_cpdrigid=(255, 220, 0), phase2_pcaicp=(255, 60, 220))
    labels = dict(gabi="1. Gabi PCA+ICP (anchor)",
                  phase2_cpdrigid="2. SSM+FEM, original CPD-rigid init",
                  phase2_pcaicp="3. SSM+FEM, PCA+ICP init (this test)")

    def panel(key):
        warped_mask, d = panels[key]
        img = np.stack([to_u8(normalize_image(us_img[us_z]))] * 3, axis=-1)
        img[boundary(us_mask[us_z])] = (255, 255, 255)
        img[boundary(warped_mask[us_z])] = colors[key]
        im = Image.fromarray(img).resize((380, 380))
        draw = ImageDraw.Draw(im)
        draw.text((5, 5), labels[key], fill=(255, 255, 0))
        draw.text((5, 360), f"Dice={d:.3f}", fill=(255, 255, 0))
        return im

    keys = ["gabi", "phase2_cpdrigid", "phase2_pcaicp"]
    canvas = Image.new("RGB", (380 * 3 + 20, 380 + 40), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), f"{pid}: US slice z={us_z}, white = true US gland boundary in every panel", fill=(255, 255, 0))
    for i, k in enumerate(keys):
        canvas.paste(panel(k), (i * 390, 40))
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{pid}.png")
    canvas.save(out_path)
    return out_path


def main():
    ssm = np.load(os.path.join(HERE, "outputs", "gmm_fem", "ssm.npz"))
    Z, modes, eigvals = ssm["mean_shape"], ssm["modes"], ssm["eigenvalues"]
    print(f"loaded SSM: mean_shape {Z.shape}, {modes.shape[1]} modes, "
          f"built from {len(ssm['used_patients'])} patients (excludes all 5 val patients)")
    K_fem, tets, total_vol = build_stiffness_matrix(Z, nu=0.49)
    print(f"{len(tets)} tetrahedra, total mesh volume {total_vol / 1000:.1f} cc\n")

    rows = []
    for pid in PATIENTS:
        print(f"=== {pid} ===", flush=True)
        try:
            row, panels, us_img, us_mask = run_patient(pid, Z, modes, eigvals, K_fem)
            rows.append(row)
            print(f"  anchor  Gabi PCA+ICP:              Dice={row['dice_gabi_pca_icp']:.3f}  "
                  f"resid={row['resid_gabi_mm']:.2f}mm")
            print(f"  phase1  CPD-rigid init (original):  Dice={row['dice_phase1_cpdrigid_init']:.3f}  "
                  f"resid={row['resid_phase1_cpdrigid_init_mm']:.2f}mm")
            print(f"  phase1  PCA+ICP init (this test):   Dice={row['dice_phase1_pcaicp_init']:.3f}  "
                  f"resid={row['resid_phase1_pcaicp_init_mm']:.2f}mm")
            print(f"  phase2  CPD-rigid init (original):  Dice={row['dice_phase2_cpdrigid_init']:.3f}  "
                  f"resid={row['resid_phase2_cpdrigid_init_mm']:.2f}mm")
            print(f"  phase2  PCA+ICP init (this test):   Dice={row['dice_phase2_pcaicp_init']:.3f}  "
                  f"resid={row['resid_phase2_pcaicp_init_mm']:.2f}mm")
            out_path = save_visual(pid, panels, us_img, us_mask)
            print(f"  saved visual: {out_path}\n", flush=True)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}\n", flush=True)
            rows.append({"patient": pid, "status": f"FAILED: {e}"})

    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "comparison_summary.csv")
    df.to_csv(csv_path, index=False)

    ok = df[df.get("dice_phase1_cpdrigid_init").notna()] if "dice_phase1_cpdrigid_init" in df else df.iloc[0:0]
    print(f"\n=== Summary across {len(ok)}/{len(PATIENTS)} patients ===")
    if len(ok):
        for col, label in [
            ("dice_gabi_pca_icp", "Gabi PCA+ICP (anchor)"),
            ("dice_phase1_cpdrigid_init", "Phase1 SSM-only, CPD-rigid init (original)"),
            ("dice_phase1_pcaicp_init", "Phase1 SSM-only, PCA+ICP init (this test)"),
            ("dice_phase2_cpdrigid_init", "Phase2 SSM+FEM, CPD-rigid init (original)"),
            ("dice_phase2_pcaicp_init", "Phase2 SSM+FEM, PCA+ICP init (this test)"),
        ]:
            print(f"{label:<44} Dice mean={ok[col].mean():.3f} std={ok[col].std():.3f} "
                  f"min={ok[col].min():.3f} max={ok[col].max():.3f}")
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()
