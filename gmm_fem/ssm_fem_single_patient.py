"""Single-patient check: does adding the biomechanical FEM term (Khallaghi,
Sanchez, Rasoulian et al., IEEE TMI 2015, "Statistical Biomechanical
Surface Registration" -- `papers/Statistical_Biomechanical_Surface_Reg_...`)
on top of gmm_fem's existing Phase 1 (SSM-only, Rasoulian et al. 2012)
improve TCIA registration, and how does it compare to the Gabi et al.
PCA+ICP method (`check_paper_rigid_on_tcia.py`)? One TCIA patient
(Prostate-MRI-US-Biopsy-0001), using its real prostate segmentation and
biopsy-point landmarks (for validation only, not used to fit anything).

Honest, flagged simplifications vs. the paper (see also gmm_fem/fem.py):
1. Mesh via scipy Delaunay, not TetGen (dependency build failure in this
   environment) -- every FE node is a surface point, no interior Steiner
   nodes, so the paper's Phi interpolation matrix (Eq 5) is simply the
   identity and isn't built at all.
2. The paper jointly fits ONE shared shape instance to BOTH MR and US
   observations (Eq 12-14), with MR/US differing only in their rigid pose
   and FEM displacement. Here, each modality's SSM shape+rigid fit stays
   exactly what Phase 1 (`register_and_validate.py`'s `fit_ssm_to_surface`)
   already computes independently -- not re-derived jointly. The FEM term
   is then added per modality ON TOP of that already-fixed fit (Eq 15-16's
   M-step only, holding shape parameters b and rigid pose fixed, which the
   paper's own Eq 4 update order supports: FEM runs after pose+shape in
   each EM pass). This is weaker than the paper's full joint EM but is
   exactly what gmm_fem's own CONTINUE_HERE.md called "Phase 2: a
   biomechanical FEM deformation term on top of this rigid step."
3. Phase 1's two independent SSM fits (Z_mr, Z_us) are then each pulled
   further by the FEM term toward their own observed surface -- giving
   Z_mr_fem, Z_us_fem, STILL sharing the same M=800 template vertex index,
   now with real nonrigid displacement info on top of the shared rigid
   Kabsch Phase 1 used. Since this is no longer a single rigid transform,
   the final MR->US warp is a thin-plate-spline fit between these two
   point sets (scipy.interpolate.RBFInterpolator, kernel="thin_plate_spline")
   rather than Phase 1's closed-form Kabsch -- TPS is explicitly one of
   the paper's own cited "interpolation-inspired" non-rigid model families
   (Section I-A), not an arbitrary substitute.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fem import build_stiffness_matrix  # noqa: E402
from register_and_validate import fit_ssm_to_surface, kabsch_rigid  # noqa: E402
from ssm_build import mask_to_surface_points  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tcia_loader as tl  # noqa: E402
from fit_point_affine import dice, extract_point_pairs, warp_mr_mask_to_us  # noqa: E402
from run_zone_model import normalize_image  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "gmm_fem")


def init_sigma2(Z, X):
    d2 = np.sum((X[None, :, :] - Z[:, None, :]) ** 2, axis=-1)
    return d2.mean() / 3.0


def fem_refine(Z_base, X_obs, K, beta=10.0, n_iters=15):
    """Eq 8/15-16/17 of the paper, single modality, rigid pose + shape
    parameters already fixed (see module docstring, simplification 2):
    solves for the FEM displacement field u that pulls Z_base toward
    X_obs, regularized by the stiffness matrix K. Returns (Z_base+u, final
    sigma2, final mean correspondence distance -- a convergence sanity
    check, not itself a reported metric)."""
    M = len(Z_base)
    u = np.zeros_like(Z_base)
    sigma2 = init_sigma2(Z_base, X_obs)
    for it in range(n_iters):
        T = Z_base + u
        d2 = np.sum((X_obs[None, :, :] - T[:, None, :]) ** 2, axis=-1)  # (M,N)
        P = np.exp(-0.5 * d2 / sigma2)
        P = P / np.maximum(P.sum(axis=0, keepdims=True), 1e-300)  # normalized over m, per observed point n (Eq 8, w=0)
        w = P.sum(axis=1)  # (M,) total responsibility per template point
        N_P = P.sum()
        sigma2 = max((P * d2).sum() / (3 * N_P), 1e-6)  # Eq 17

        rhs = (P @ X_obs) - w[:, None] * Z_base  # (M,3), Upsilon_FEM with s=1,R=I,t=0,y=Z_base
        Gamma = sp.diags(np.repeat(w, 3)) + beta * sigma2 * K  # Gamma_FEM, same simplification
        u = spsolve(Gamma.tocsr(), rhs.ravel()).reshape(M, 3)
    mean_corr_dist = np.sqrt((P * d2).sum() / P.sum())
    return Z_base + u, sigma2, mean_corr_dist


def boundary(mask, thickness=2):
    eroded = ndimage.binary_erosion(mask, iterations=thickness)
    return mask & ~eroded


def to_u8(img_float01):
    return (img_float01 * 255).clip(0, 255).astype(np.uint8)


def main():
    patient = "Prostate-MRI-US-Biopsy-0001"
    ssm = np.load(os.path.join(OUT_DIR, "ssm.npz"))
    Z, modes, eigvals = ssm["mean_shape"], ssm["modes"], ssm["eigenvalues"]
    print(f"loaded TCIA SSM: mean_shape {Z.shape}, {modes.shape[1]} modes, built from {len(ssm['used_patients'])} patients")

    print("building FEM stiffness matrix from the SSM mean shape (Delaunay tetrahedralization)...")
    K, tets, total_vol = build_stiffness_matrix(Z, nu=0.49)
    print(f"{len(tets)} tetrahedra, total mesh volume {total_vol / 1000:.1f} cc")

    df = tl.load_biopsy_points(patient)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    mr_series = df.loc[df["Series Instance UID (US)"] == us_series, "Series Instance UID (MRI)"].dropna().unique()[0]
    mr_mask, mr_affine = tl.load_mr_mask(patient, mr_series, "Prostate")
    us_arr, us_affine, voxel_size = tl.load_us_volume(patient, us_series)
    us_mask = tl.load_us_prostate_mask(patient, us_series, us_arr.shape, us_affine, voxel_size)
    mri_pts, us_pts = extract_point_pairs(df, us_series)

    mr_surface = mask_to_surface_points(mr_mask, mr_affine, n_points=2000)
    us_surface = mask_to_surface_points(us_mask, us_affine, n_points=2000)

    print("\nPhase 1 (SSM-only, existing/unchanged): fitting SSM independently to MR and US surfaces...")
    Z_mr = fit_ssm_to_surface(Z, modes, eigvals, mr_surface)
    Z_us = fit_ssm_to_surface(Z, modes, eigvals, us_surface)
    T_phase1 = kabsch_rigid(Z_mr, Z_us)
    warped_phase1 = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_phase1)
    d_phase1 = dice(warped_phase1, us_mask)
    resid_phase1 = np.linalg.norm(
        (T_phase1[:3, :3] @ mri_pts.T).T + T_phase1[:3, 3] - us_pts, axis=1)
    print(f"Phase 1 (SSM-only) Dice={d_phase1:.3f}, resid_mean={resid_phase1.mean():.2f}mm")

    print("\nPhase 2 (+ FEM term): refining each modality's SSM fit toward its own surface...")
    Z_mr_fem, sigma2_mr, dist_mr = fem_refine(Z_mr, mr_surface, K, beta=10.0)
    Z_us_fem, sigma2_us, dist_us = fem_refine(Z_us, us_surface, K, beta=10.0)
    print(f"MR FEM refine: final sigma2={sigma2_mr:.3f}, mean correspondence dist={dist_mr:.2f}mm")
    print(f"US FEM refine: final sigma2={sigma2_us:.3f}, mean correspondence dist={dist_us:.2f}mm")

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
            dst_phys = (dst_affine @ idx)[:3].T  # (N,3)
            src_phys = backward_fn(dst_phys)  # (N,3), TPS-predicted source physical coord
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
    resid_fem = np.linalg.norm(pred_us_pts - us_pts, axis=1)
    print(f"\nPhase 2 (SSM + FEM, TPS-warped) Dice={d_fem:.3f}, resid_mean={resid_fem.mean():.2f}mm")

    print(f"\n=== Summary, {patient} ===")
    print(f"{'method':<38}{'Dice':>8}{'resid_mean_mm':>16}")
    print(f"{'landmark Kabsch fit (ceiling)':<38}{0.885:>8.3f}{'(not held out)':>16}")
    print(f"{'PCA+ICP (Gabi et al., no landmarks)':<38}{0.884:>8.3f}{'n/a (no held-out pts)':>16}")
    print(f"{'Phase 1: SSM-only (Rasoulian)':<38}{d_phase1:>8.3f}{resid_phase1.mean():>16.2f}")
    print(f"{'Phase 2: SSM + FEM (Khallaghi)':<38}{d_fem:>8.3f}{resid_fem.mean():>16.2f}")

    # Visual
    us_img = us_arr.astype(np.float32)
    us_z = int(us_mask.reshape(us_mask.shape[0], -1).sum(axis=1).argmax())

    def panel(warped_mask, color, text, d):
        img = np.stack([to_u8(normalize_image(us_img[us_z]))] * 3, axis=-1)
        img[boundary(us_mask[us_z])] = (255, 255, 255)
        img[boundary(warped_mask[us_z])] = color
        im = Image.fromarray(img).resize((420, 420))
        draw = ImageDraw.Draw(im)
        draw.text((5, 5), text, fill=(255, 255, 0))
        draw.text((5, 400), f"Dice={d:.3f}", fill=(255, 255, 0))
        return im

    panels = [
        panel(warped_phase1, (0, 200, 255), "Phase 1: SSM-only", d_phase1),
        panel(warped_fem, (255, 60, 220), "Phase 2: SSM + FEM", d_fem),
    ]
    canvas = Image.new("RGB", (420 * 2 + 10, 420 + 40), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), f"{patient}: US slice z={us_z}, white = true US gland boundary in both panels", fill=(255, 255, 0))
    for i, p in enumerate(panels):
        canvas.paste(p, (i * 430, 40))
    out_path = os.path.join(OUT_DIR, f"ssm_fem_check_{patient}.png")
    canvas.save(out_path)
    print(f"\nsaved visual comparison: {out_path}")


if __name__ == "__main__":
    main()
