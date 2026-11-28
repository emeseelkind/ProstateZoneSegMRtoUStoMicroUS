"""Compares three MRI->US prostate registration methods against simple
landmark (biopsy-point) registration, on the same 5 TCIA patients, using
each patient's real prostate segmentation (MR SEG + US-space STL) for Dice
and real biopsy tip/base points for the landmark method and for held-out
residual checks.

Methods:
  1. Landmark registration (simple baseline): closed-form Kabsch rigid fit
     directly from this patient's own biopsy tip/base point correspondences
     (`fit_point_affine.py` / `tcia_loader.py`'s data). This is the
     "annotated points" method -- no images or surfaces used at all.
  2. Gabi et al. ("Global to Local Registration", d'Albenzio et al. 2026,
     `papers/Global_to_Local_Registration_Gabi.pdf`, Section 2.1): per-case
     PCA + ICP rigid surface registration between the MR and US gland
     surfaces, no landmarks. Reuses `unigradicon_muregpro/rigid_init.py`
     1:1 (same pca_init/icp_refine used for its mu-RegPro reproduction).
  3. Khallaghi et al. ("Statistical Biomechanical Surface Registration",
     IEEE TMI 2015, `papers/Statistical_Biomechanical_Surface_Reg_...pdf`):
     this project's `gmm_fem` Phase 1 (Rasoulian et al. 2012 population SSM
     fit to each surface + Kabsch between the two fits) followed by Phase 2
     (Khallaghi's FEM biomechanical term refining each fit toward its own
     surface, then a thin-plate-spline warp between the two refined point
     sets). Reuses `gmm_fem/register_and_validate.py` and `gmm_fem/fem.py`
     unchanged; see `gmm_fem/ssm_fem_single_patient.py` (this script
     generalizes that single-patient check to 5 patients, with the Gabi
     method now computed directly rather than hardcoded).

All three registration methods are validated the same way: Dice between
the method's warped MR gland mask and the patient's true US-space gland
mask (STL rasterization), and mean residual (mm) against the patient's
biopsy points (held out for methods 2/3, which never see them; method 1
uses ALL biopsy points to fit, so its residual is a fit-quality number, not
held-out generalization -- noted in the output, not glossed over).

Patients: first 5 of `gmm_fem/val_patients.json` with complete data (MR
SEG + US STL + biopsy.xlsx rows) confirmed present -- 0001, 0002, 0003,
0005, 0006. All 5 are in the SSM's own held-out validation set (excluded
from `ssm_build.py`'s training pool), so method 3 has no leakage either.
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
from rigid_init import icp_refine, pca_init  # noqa: E402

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
OUT_DIR = os.path.join(HERE, "outputs", "registration_method_comparison")


def to_4x4(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def fem_refine(Z_base, X_obs, K, beta=10.0, n_iters=15):
    """Same as gmm_fem/ssm_fem_single_patient.py's fem_refine -- see that
    module's docstring for the paper correspondence (Eq 8/15-16/17)."""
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
    t_load = time.time()
    d = load_patient(pid)
    print(f"    [{time.time() - t_load:6.1f}s] patient data loaded (MR mask, US volume+mask, biopsy pts)", flush=True)
    mr_mask, mr_affine = d["mr_mask"], d["mr_affine"]
    us_mask, us_affine = d["us_mask"], d["us_affine"]
    mri_pts, us_pts = d["mri_pts"], d["us_pts"]

    import time
    t0_wall = time.time()

    def log(msg):
        print(f"    [{time.time() - t0_wall:6.1f}s] {msg}", flush=True)

    # --- Method 1: simple landmark (biopsy-point) registration ---
    T_landmark = kabsch_rigid(mri_pts, us_pts)
    R, t = T_landmark[:3, :3], T_landmark[:3, 3]
    warped_landmark = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_landmark)
    d_landmark = dice(warped_landmark, us_mask)
    resid_landmark = np.linalg.norm((R @ mri_pts.T).T + t - us_pts, axis=1).mean()
    log("method 1 (landmark) done")

    # --- Method 2: Gabi et al. PCA + ICP (surface-based, no landmarks) ---
    mr_surface = mask_to_surface_points(mr_mask, mr_affine, n_points=2000)
    us_surface = mask_to_surface_points(us_mask, us_affine, n_points=2000)
    log("surfaces extracted (marching cubes + sampling)")
    R0, t0 = pca_init(mr_surface, us_surface)
    log("PCA init done")
    R_icp, t_icp = icp_refine(mr_surface, us_surface, R0, t0, n_iters=30)
    T_gabi = to_4x4(R_icp, t_icp)
    warped_gabi = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_gabi)
    d_gabi = dice(warped_gabi, us_mask)
    resid_gabi = np.linalg.norm((R_icp @ mri_pts.T).T + t_icp - us_pts, axis=1).mean()
    log("method 2 (Gabi PCA+ICP) done")

    # --- Method 3a: gmm_fem Phase 1, SSM-only (Rasoulian et al. 2012) ---
    Z_mr = fit_ssm_to_surface(ssm_Z, ssm_modes, ssm_eigvals, mr_surface)
    log("SSM fit to MR surface done")
    Z_us = fit_ssm_to_surface(ssm_Z, ssm_modes, ssm_eigvals, us_surface)
    log("SSM fit to US surface done")
    T_phase1 = kabsch_rigid(Z_mr, Z_us)
    warped_phase1 = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_phase1)
    d_phase1 = dice(warped_phase1, us_mask)
    resid_phase1 = np.linalg.norm(
        (T_phase1[:3, :3] @ mri_pts.T).T + T_phase1[:3, 3] - us_pts, axis=1).mean()
    log("method 3a (SSM-only) done")

    # --- Method 3b: gmm_fem Phase 2, + FEM term (Khallaghi et al. 2015) ---
    Z_mr_fem = fem_refine(Z_mr, mr_surface, K_fem, beta=10.0)
    log("FEM refine MR done")
    Z_us_fem = fem_refine(Z_us, us_surface, K_fem, beta=10.0)
    log("FEM refine US done")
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

    panels = dict(landmark=(warped_landmark, d_landmark), gabi=(warped_gabi, d_gabi),
                  phase1=(warped_phase1, d_phase1), fem=(warped_fem, d_fem))
    us_img, us_mask_full = d["us_arr"], us_mask

    return dict(
        patient=pid, n_biopsy_points=len(mri_pts),
        dice_landmark=d_landmark, resid_landmark_mm=resid_landmark,
        dice_gabi_pca_icp=d_gabi, resid_gabi_mm=resid_gabi,
        dice_phase1_ssm=d_phase1, resid_phase1_mm=resid_phase1,
        dice_phase2_ssm_fem=d_fem, resid_fem_mm=resid_fem,
    ), panels, us_img, us_mask_full


def save_visual(pid, panels, us_img, us_mask):
    us_z = int(us_mask.reshape(us_mask.shape[0], -1).sum(axis=1).argmax())
    colors = dict(landmark=(255, 140, 0), gabi=(0, 200, 255),
                  phase1=(255, 220, 0), fem=(255, 60, 220))
    labels = dict(landmark="1. Landmark (biopsy pts)", gabi="2. Gabi PCA+ICP",
                  phase1="3a. SSM-only (Rasoulian)", fem="3b. SSM+FEM (Khallaghi)")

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

    keys = ["landmark", "gabi", "phase1", "fem"]
    canvas = Image.new("RGB", (380 * 4 + 30, 380 + 40), (0, 0, 0))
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
          f"built from {len(ssm['used_patients'])} patients (excludes all val patients)")
    print("building FEM stiffness matrix from the SSM mean shape (Delaunay tetrahedralization)...")
    K_fem, tets, total_vol = build_stiffness_matrix(Z, nu=0.49)
    print(f"{len(tets)} tetrahedra, total mesh volume {total_vol / 1000:.1f} cc\n")

    rows = []
    for pid in PATIENTS:
        print(f"=== {pid} ===", flush=True)
        try:
            row, panels, us_img, us_mask = run_patient(pid, Z, modes, eigvals, K_fem)
            rows.append(row)
            print(f"  1. landmark (biopsy pts):  Dice={row['dice_landmark']:.3f}  "
                  f"fit-resid={row['resid_landmark_mm']:.2f}mm (not held out -- uses all points)")
            print(f"  2. Gabi PCA+ICP:           Dice={row['dice_gabi_pca_icp']:.3f}  "
                  f"held-out resid={row['resid_gabi_mm']:.2f}mm")
            print(f"  3a. SSM-only (Rasoulian):  Dice={row['dice_phase1_ssm']:.3f}  "
                  f"held-out resid={row['resid_phase1_mm']:.2f}mm")
            print(f"  3b. SSM+FEM (Khallaghi):   Dice={row['dice_phase2_ssm_fem']:.3f}  "
                  f"held-out resid={row['resid_fem_mm']:.2f}mm")
            out_path = save_visual(pid, panels, us_img, us_mask)
            print(f"  saved visual: {out_path}\n", flush=True)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}\n", flush=True)
            rows.append({"patient": pid, "status": f"FAILED: {e}"})

    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "comparison_summary.csv")
    df.to_csv(csv_path, index=False)

    ok = df[df.get("dice_landmark").notna()] if "dice_landmark" in df else df.iloc[0:0]
    print(f"\n=== Summary across {len(ok)}/{len(PATIENTS)} patients ===")
    if len(ok):
        for col, label in [
            ("dice_landmark", "1. Landmark (biopsy pts)"),
            ("dice_gabi_pca_icp", "2. Gabi et al. PCA+ICP"),
            ("dice_phase1_ssm", "3a. SSM-only (Rasoulian 2012)"),
            ("dice_phase2_ssm_fem", "3b. SSM+FEM (Khallaghi 2015)"),
        ]:
            print(f"{label:<32} Dice mean={ok[col].mean():.3f} std={ok[col].std():.3f} "
                  f"min={ok[col].min():.3f} max={ok[col].max():.3f}")
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()
