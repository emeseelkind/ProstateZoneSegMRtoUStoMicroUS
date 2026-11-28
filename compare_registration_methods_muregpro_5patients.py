"""Compares two MRI->US prostate registration methods on 5 mu-RegPro
challenge cases (real paired MR/TRUS, Zenodo 8004388), analogous to
`compare_registration_methods_5patients.py`'s TCIA comparison but without a
landmark/biopsy-point method (mu-RegPro has no biopsy points -- its 5
per-case anatomical landmark channels are used here only as a held-out
residual check, never to fit anything, same convention as
`gmm_fem/register_and_validate_muregpro.py`).

Methods:
  1. Gabi et al. ("Global to Local Registration", d'Albenzio et al. 2026)
     PCA + ICP rigid surface registration between the MR and US gland
     surfaces, no landmarks. Reuses `unigradicon_muregpro/rigid_init.py`'s
     `fit_rigid` (pca_init + icp_refine) unchanged.
  2. Khallaghi et al. ("Statistical Biomechanical Surface Registration",
     IEEE TMI 2015): this project's `gmm_fem` Phase 1 (Rasoulian et al.
     2012 population SSM, built from mu-RegPro training cases via
     `ssm_build_muregpro.py` -> `outputs/gmm_fem/ssm_muregpro.npz`, fit to
     each surface + Kabsch between the two fits) followed by Phase 2
     (Khallaghi's FEM biomechanical term refining each fit toward its own
     surface, then a thin-plate-spline warp between the two refined point
     sets). Reuses `gmm_fem/register_and_validate.py`'s fitting logic and
     `compare_registration_methods_5patients.py`'s `fem_refine` unchanged.

Both methods are validated the same way: Dice between the method's warped
MR gland mask and the case's true US gland mask, and mean residual (mm)
against the case's real MR/US landmark pairs (`outputs/muregpro_landmarks.csv`,
extracted by `extract_muregpro_landmarks.py`) -- genuinely held out, never
used to fit either method.

Cases: first 5 of mu-RegPro's own val split (`case000065`..`case000069`),
the same cases already checked SSM-only in
`outputs/gmm_fem/gmm_fem_muregpro_summary.csv` -- all excluded from
`ssm_muregpro.npz`'s training pool, so no leakage for method 2 either.
"""
import os
import sys
import time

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
import muregpro_loader as ml  # noqa: E402

CASES = ["case000065", "case000066", "case000067", "case000068", "case000069"]
SPLIT = "val"
N_POINTS = 1000
OUT_DIR = os.path.join(HERE, "outputs", "registration_method_comparison_muregpro")
SSM_PATH = os.path.join(HERE, "outputs", "gmm_fem", "ssm_muregpro.npz")
LANDMARKS_CSV = os.path.join(HERE, "outputs", "muregpro_landmarks.csv")


def to_4x4(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def dice(a, b):
    inter = np.logical_and(a, b).sum()
    return 2 * inter / (a.sum() + b.sum())


def apply_affine(affine, pts):
    h = np.hstack([pts, np.ones((len(pts), 1))])
    return (affine @ h.T).T[:, :3]


def fem_refine(Z_base, X_obs, K, beta=10.0, n_iters=15):
    """Same as compare_registration_methods_5patients.py's fem_refine --
    see that module's docstring for the paper correspondence (Eq 8/15-16/17)."""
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


def warp_mask_rigid(mask, src_affine, dst_shape, dst_affine, src_to_dst_affine):
    """Same convention as gmm_fem/register_and_validate_muregpro.py's
    warp_mask_nearest -- ITK (x,y,z) index order, ndarray is (Z,Y,X)."""
    dst_to_src = np.linalg.inv(src_to_dst_affine)
    phys_to_src_vox = np.linalg.inv(src_affine)
    z, y, x = np.meshgrid(*[np.arange(s) for s in dst_shape], indexing="ij")
    idx_xyz = np.stack([x.ravel(), y.ravel(), z.ravel(), np.ones(x.size)])
    dst_phys = dst_affine @ idx_xyz
    src_phys = dst_to_src @ dst_phys
    src_vox_xyz = np.round((phys_to_src_vox @ src_phys)[:3]).astype(int)
    src_shape_xyz = np.array(mask.shape)[::-1]
    in_bounds = np.all((src_vox_xyz >= 0) & (src_vox_xyz < src_shape_xyz[:, None]), axis=0)
    out = np.zeros(x.size, dtype=bool)
    valid = src_vox_xyz[:, in_bounds]
    out[in_bounds] = mask[valid[2], valid[1], valid[0]]
    return out.reshape(dst_shape)


def warp_mask_nonrigid(mask, src_affine, dst_shape, dst_affine, backward_fn, chunk=100_000):
    """Same indexing convention as warp_mask_rigid, but the dst->src
    mapping comes from a nonrigid `backward_fn` (an RBFInterpolator)
    instead of a fixed affine inverse. Chunked over query points so the
    interpolator's O(n_query * n_centers) cost stays bounded."""
    phys_to_src_vox = np.linalg.inv(src_affine)
    z, y, x = np.meshgrid(*[np.arange(s) for s in dst_shape], indexing="ij")
    idx_xyz = np.stack([x.ravel(), y.ravel(), z.ravel(), np.ones(x.size)])
    dst_phys = (dst_affine @ idx_xyz)[:3].T  # (N,3)

    src_phys = np.empty_like(dst_phys)
    for i in range(0, len(dst_phys), chunk):
        src_phys[i:i + chunk] = backward_fn(dst_phys[i:i + chunk])

    src_phys_h = np.hstack([src_phys, np.ones((len(src_phys), 1))]).T
    src_vox_xyz = np.round((phys_to_src_vox @ src_phys_h)[:3]).astype(int)
    src_shape_xyz = np.array(mask.shape)[::-1]
    in_bounds = np.all((src_vox_xyz >= 0) & (src_vox_xyz < src_shape_xyz[:, None]), axis=0)
    out = np.zeros(x.size, dtype=bool)
    valid = src_vox_xyz[:, in_bounds]
    out[in_bounds] = mask[valid[2], valid[1], valid[0]]
    return out.reshape(dst_shape)


def boundary(mask, thickness=2):
    eroded = ndimage.binary_erosion(mask, iterations=thickness)
    return mask & ~eroded


def to_u8(img_float01):
    lo, hi = np.percentile(img_float01, [0.5, 99.5])
    img_float01 = np.clip(img_float01, lo, hi)
    norm = (img_float01 - lo) / max(hi - lo, 1e-6)
    return (norm * 255).clip(0, 255).astype(np.uint8)


def run_case(case_id, ssm_Z, ssm_modes, ssm_eigvals, K_fem, landmarks):
    t0 = time.time()

    def log(msg):
        print(f"    [{time.time() - t0:6.1f}s] {msg}", flush=True)

    mr_mask, mr_affine = ml.gland_mask(case_id, SPLIT, "mr")
    us_mask, us_affine = ml.gland_mask(case_id, SPLIT, "us")
    log("masks loaded")

    case_lm = landmarks[landmarks["case_id"] == case_id]
    mri_pts = case_lm[["mr_x", "mr_y", "mr_z"]].to_numpy()
    us_pts = case_lm[["us_x", "us_y", "us_z"]].to_numpy()

    mr_surface = mask_to_surface_points(mr_mask, mr_affine, n_points=N_POINTS)
    us_surface = mask_to_surface_points(us_mask, us_affine, n_points=N_POINTS)
    log("surfaces extracted (marching cubes + sampling)")

    # --- Method 1: Gabi et al. PCA + ICP (surface-based, no landmarks) ---
    T_gabi = fit_rigid(mr_surface, us_surface)
    warped_gabi = warp_mask_rigid(mr_mask, mr_affine, us_mask.shape, us_affine, T_gabi)
    d_gabi = dice(warped_gabi, us_mask)
    resid_gabi = np.linalg.norm(apply_affine(T_gabi, mri_pts) - us_pts, axis=1).mean()
    log("method 1 (Gabi PCA+ICP) done")

    # --- Method 2a: gmm_fem Phase 1, SSM-only (Rasoulian et al. 2012) ---
    Z_mr = fit_ssm_to_surface(ssm_Z, ssm_modes, ssm_eigvals, mr_surface)
    Z_us = fit_ssm_to_surface(ssm_Z, ssm_modes, ssm_eigvals, us_surface)
    T_phase1 = kabsch_rigid(Z_mr, Z_us)
    warped_phase1 = warp_mask_rigid(mr_mask, mr_affine, us_mask.shape, us_affine, T_phase1)
    d_phase1 = dice(warped_phase1, us_mask)
    resid_phase1 = np.linalg.norm(apply_affine(T_phase1, mri_pts) - us_pts, axis=1).mean()
    log("method 2a (SSM-only) done")

    # --- Method 2b: gmm_fem Phase 2, + FEM term (Khallaghi et al. 2015) ---
    Z_mr_fem = fem_refine(Z_mr, mr_surface, K_fem, beta=10.0)
    Z_us_fem = fem_refine(Z_us, us_surface, K_fem, beta=10.0)
    log("FEM refine done")
    forward_tps = RBFInterpolator(Z_mr_fem, Z_us_fem, kernel="thin_plate_spline", smoothing=0.1)
    backward_tps = RBFInterpolator(Z_us_fem, Z_mr_fem, kernel="thin_plate_spline", smoothing=0.1)

    warped_fem = warp_mask_nonrigid(mr_mask, mr_affine, us_mask.shape, us_affine, backward_tps)
    d_fem = dice(warped_fem, us_mask)
    pred_us_pts = forward_tps(mri_pts)
    resid_fem = np.linalg.norm(pred_us_pts - us_pts, axis=1).mean()
    log("method 2b (SSM+FEM) done")

    panels = dict(gabi=(warped_gabi, d_gabi), phase1=(warped_phase1, d_phase1), fem=(warped_fem, d_fem))

    us_img, _, _ = ml.load_image(case_id, SPLIT, "us_images")

    return dict(
        case=case_id, n_landmarks=len(mri_pts),
        dice_gabi_pca_icp=d_gabi, resid_gabi_mm=resid_gabi,
        dice_phase1_ssm=d_phase1, resid_phase1_mm=resid_phase1,
        dice_phase2_ssm_fem=d_fem, resid_fem_mm=resid_fem,
    ), panels, us_img, us_mask


def save_visual(case_id, panels, us_img, us_mask):
    us_z = int(us_mask.reshape(us_mask.shape[0], -1).sum(axis=1).argmax())
    colors = dict(gabi=(0, 200, 255), phase1=(255, 220, 0), fem=(255, 60, 220))
    labels = dict(gabi="1. Gabi PCA+ICP", phase1="2a. SSM-only (Rasoulian)", fem="2b. SSM+FEM (Khallaghi)")

    def panel(key):
        warped_mask, d = panels[key]
        img = np.stack([to_u8(us_img[us_z])] * 3, axis=-1)
        img[boundary(us_mask[us_z])] = (255, 255, 255)
        img[boundary(warped_mask[us_z])] = colors[key]
        im = Image.fromarray(img).resize((380, 380))
        draw = ImageDraw.Draw(im)
        draw.text((5, 5), labels[key], fill=(255, 255, 0))
        draw.text((5, 360), f"Dice={d:.3f}", fill=(255, 255, 0))
        return im

    keys = ["gabi", "phase1", "fem"]
    canvas = Image.new("RGB", (380 * 3 + 20, 380 + 40), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), f"{case_id}: US slice z={us_z}, white = true US gland boundary in every panel", fill=(255, 255, 0))
    for i, k in enumerate(keys):
        canvas.paste(panel(k), (i * 390, 40))
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{case_id}.png")
    canvas.save(out_path)
    return out_path


def main():
    ssm = np.load(SSM_PATH)
    Z, modes, eigvals = ssm["mean_shape"], ssm["modes"], ssm["eigenvalues"]
    print(f"loaded SSM: mean_shape {Z.shape}, {modes.shape[1]} modes, "
          f"built from {len(ssm['used_patients'])} cases (excludes all val cases)")
    print("building FEM stiffness matrix from the SSM mean shape (Delaunay tetrahedralization)...")
    K_fem, tets, total_vol = build_stiffness_matrix(Z, nu=0.49)
    print(f"{len(tets)} tetrahedra, total mesh volume {total_vol / 1000:.1f} cc\n")

    landmarks = pd.read_csv(LANDMARKS_CSV)

    rows = []
    for case_id in CASES:
        print(f"=== {case_id} ===", flush=True)
        try:
            row, panels, us_img, us_mask = run_case(case_id, Z, modes, eigvals, K_fem, landmarks)
            rows.append(row)
            print(f"  1. Gabi PCA+ICP:           Dice={row['dice_gabi_pca_icp']:.3f}  "
                  f"held-out resid={row['resid_gabi_mm']:.2f}mm")
            print(f"  2a. SSM-only (Rasoulian):  Dice={row['dice_phase1_ssm']:.3f}  "
                  f"held-out resid={row['resid_phase1_mm']:.2f}mm")
            print(f"  2b. SSM+FEM (Khallaghi):   Dice={row['dice_phase2_ssm_fem']:.3f}  "
                  f"held-out resid={row['resid_fem_mm']:.2f}mm")
            out_path = save_visual(case_id, panels, us_img, us_mask)
            print(f"  saved visual: {out_path}\n", flush=True)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}\n", flush=True)
            rows.append({"case": case_id, "status": f"FAILED: {e}"})

    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "comparison_summary.csv")
    df.to_csv(csv_path, index=False)

    ok = df[df.get("dice_gabi_pca_icp").notna()] if "dice_gabi_pca_icp" in df else df.iloc[0:0]
    print(f"\n=== Summary across {len(ok)}/{len(CASES)} cases ===")
    if len(ok):
        for col, label in [
            ("dice_gabi_pca_icp", "1. Gabi et al. PCA+ICP"),
            ("dice_phase1_ssm", "2a. SSM-only (Rasoulian 2012)"),
            ("dice_phase2_ssm_fem", "2b. SSM+FEM (Khallaghi 2015)"),
        ]:
            print(f"{label:<32} Dice mean={ok[col].mean():.3f} std={ok[col].std():.3f} "
                  f"min={ok[col].min():.3f} max={ok[col].max():.3f}")
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()
