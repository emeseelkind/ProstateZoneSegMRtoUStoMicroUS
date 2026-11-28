"""Builds a statistical shape model (SSM) of the MR prostate gland surface,
via the group-wise GMM-based registration algorithm of Rasoulian, Rohling &
Abolmaesumi (IEEE TMI 2012), "Group-Wise Registration of Point Sets for
Statistical Shape Models" -- read in full (all 10 pages) before implementing.

SEPARATE from the original Stage 1 pipeline: does not import, call, or
write to anything from fit_point_affine.py / outputs/affine_reg/*_affine_fit.npz /
outputs/batch_summary.csv. Only reuses tcia_loader.py's read-only loaders.

Faithful to the paper's forward model (training shapes = noisy observations
of a deformed mean shape, Eq. 1-2) and EM scheme, with one honest, flagged
simplification: the paper's own per-subject pairwise registration step is
"stated and solved by Myronenko et al." -- i.e. is exactly Coherent Point
Drift (CPD) -- so this uses `pycpd.DeformableRegistration` (Myronenko's own
reference algorithm, via the `pycpd` package) directly for that step,
rather than re-deriving their specific TPS-grid+BFGS computational speedup
(which the paper itself describes as an implementation detail for speed,
not part of the core method). The M-step mean-shape update (their Eq. 7,
a weighted least-squares refit of Z) is correspondingly simplified to the
direct equivalent: since each subject's CPD fit already returns Phi_k(Z)
(the mean-shape points deformed to explain that subject), the new mean
shape is the across-subject average of these deformed instances at each
corresponding point index -- the standard practical form of exactly this
EM scheme, not a different algorithm.

Output: outputs/gmm_fem/ssm.npz with mean_shape (M,3), modes (3M,n_modes),
eigenvalues (n_modes,), n_points.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import trimesh
from pycpd import DeformableRegistration

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tcia_loader as tl  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "gmm_fem")


def mask_to_surface_points(mask, affine, n_points=1000, pitch_mm=None):
    """Binary mask (Z,Y,X) + voxel->physical affine -> (n_points,3) physical
    surface points, via marching cubes (trimesh) then uniform surface
    sampling (not just vertices, for even point density)."""
    verts, faces, *_ = trimesh_marching_cubes(mask)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    pts_vox, _ = trimesh.sample.sample_surface(mesh, n_points)
    pts_vox_h = np.hstack([pts_vox, np.ones((len(pts_vox), 1))])
    pts_phys = (affine @ pts_vox_h.T).T[:, :3]
    return pts_phys


def trimesh_marching_cubes(mask):
    from skimage.measure import marching_cubes
    verts, faces, normals, values = marching_cubes(mask.astype(np.uint8), level=0.5)
    return verts, faces, normals, values


def build_ssm(patient_mr_pairs, n_points_per_shape=1000, n_mean_points=800,
              n_em_iters=6, beta=2.0, alpha=2.0, max_patients_log_every=10):
    """patient_mr_pairs: list of (patient_id, mr_series). Returns
    (mean_shape (M,3), modes (3M,c), eigenvalues (c,), used_patients list).
    TCIA-specific extraction step; delegates the EM/PCA core (dataset-
    agnostic) to `build_ssm_from_shapes`."""
    training_shapes = []
    used_patients = []
    for i, (pid, mr_series) in enumerate(patient_mr_pairs):
        try:
            mr_mask, mr_affine = tl.load_mr_mask(pid, mr_series, "Prostate")
            pts = mask_to_surface_points(mr_mask, mr_affine, n_points=n_points_per_shape)
            training_shapes.append(pts)
            used_patients.append(pid)
        except Exception as e:
            print(f"  [skip] {pid}: {e}", flush=True)
        if (i + 1) % max_patients_log_every == 0:
            print(f"  extracted {len(training_shapes)}/{i+1} surfaces so far", flush=True)

    print(f"{len(training_shapes)} training surfaces extracted (of {len(patient_mr_pairs)} requested)", flush=True)
    return build_ssm_from_shapes(training_shapes, used_patients, n_mean_points=n_mean_points,
                                  n_em_iters=n_em_iters, beta=beta, alpha=alpha)


def build_ssm_from_shapes(training_shapes, used_patients, n_mean_points=800,
                           n_em_iters=6, beta=2.0, alpha=2.0):
    """Dataset-agnostic EM/PCA core (Rasoulian et al. 2012 group-wise CPD +
    Procrustes-aligned PCA, see module docstring). training_shapes: list of
    (N_i,3) physical-space surface point arrays, one per training subject.
    Returns (mean_shape (M,3), modes (3M,c), eigenvalues (c,), used_patients)."""
    K = len(training_shapes)
    assert K >= 2, "need at least 2 training shapes"

    # Initialize mean shape: resample one random training shape's own surface
    # down to n_mean_points points (mesh already in hand via its own trimesh
    # object would be cleaner, but re-deriving via nearest-neighbor
    # downsampling of its point cloud is simpler and sufficient as an init
    # -- CPD iterates past a poor init per the paper's own stated finding
    # ("not sensitive to mean shape initialization").
    rng = np.random.default_rng(0)
    init_idx = rng.choice(K)
    perm = rng.permutation(len(training_shapes[init_idx]))[:n_mean_points]
    Z = training_shapes[init_idx][perm].copy()
    M = Z.shape[0]
    print(f"mean shape initialized from patient {used_patients[init_idx]}, M={M} points", flush=True)

    deformed = [Z.copy() for _ in range(K)]  # Phi_k(Z), updated each EM iter
    for it in range(n_em_iters):
        for k in range(K):
            reg = DeformableRegistration(X=training_shapes[k], Y=Z, alpha=alpha, beta=beta)
            reg.register()
            deformed[k] = reg.TY.copy()
        Z_new = np.mean(deformed, axis=0)
        shift = np.linalg.norm(Z_new - Z, axis=1).mean()
        Z = Z_new
        print(f"EM iter {it+1}/{n_em_iters}: mean shape shift = {shift:.4f} (physical units, mm)", flush=True)

    # One final pass to get each subject's final Phi_k(Z) consistent with the converged Z
    for k in range(K):
        reg = DeformableRegistration(X=training_shapes[k], Y=Z, alpha=alpha, beta=beta)
        reg.register()
        deformed[k] = reg.TY.copy()

    # Statistical shape model: PCA on the (3M)-vectorized deformed instances,
    # Procrustes-removing rigid bias per Eq. 8 -- done here via rigid
    # (Umeyama/Kabsch, scale-free) alignment of each deformed instance onto
    # the mean shape before vectorizing, since CPD's nonrigid fit does not
    # itself guarantee a shared rigid frame across subjects.
    aligned = [procrustes_align(d, Z) for d in deformed]
    V = np.stack([a.reshape(-1) for a in aligned])  # (K, 3M)
    V_bar = V.mean(axis=0)
    S = np.cov(V - V_bar, rowvar=False)  # (3M, 3M) -- can be large; fine for M~800 (2400x2400)
    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    keep = eigvals > 1e-8
    eigvals, eigvecs = eigvals[keep], eigvecs[:, keep]

    return Z, eigvecs, eigvals, used_patients


def procrustes_align(source, target):
    """Rigid (rotation+translation, no scale -- anatomically, gland size
    variation is real shape signal, not a pose artifact) alignment of
    `source` onto `target`, same point correspondence (index-matched).
    Kabsch algorithm, closed-form."""
    src_c = source - source.mean(axis=0)
    tgt_c = target - target.mean(axis=0)
    H = src_c.T @ tgt_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    aligned = (R @ src_c.T).T + target.mean(axis=0)
    return aligned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=120,
                     help="SSM training population size, sampled from the 793 "
                          "available (823 confirmed-good MR masks minus the 30 "
                          "original Stage 1 validation patients, to avoid leakage)")
    ap.add_argument("--n-points-per-shape", type=int, default=1000)
    ap.add_argument("--n-mean-points", type=int, default=800)
    ap.add_argument("--n-em-iters", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    pool = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssm_pool.json")))
    mr_series_df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssm_pool_mrseries.csv")).set_index("patient")["mr_series"]
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(pool, size=min(args.n_patients, len(pool)), replace=False).tolist()
    pairs = [(pid, mr_series_df[pid]) for pid in chosen]
    print(f"building SSM from {len(pairs)} patients (pool size {len(pool)})", flush=True)

    Z, modes, eigvals, used = build_ssm(
        pairs, n_points_per_shape=args.n_points_per_shape,
        n_mean_points=args.n_mean_points, n_em_iters=args.n_em_iters,
    )
    out_path = os.path.join(OUT_DIR, "ssm.npz")
    np.savez(out_path, mean_shape=Z, modes=modes, eigenvalues=eigvals,
             used_patients=np.array(used), n_requested=args.n_patients)
    print(f"saved {out_path}: mean_shape {Z.shape}, modes {modes.shape}, "
          f"{len(eigvals)} nonzero modes, built from {len(used)} patients")


if __name__ == "__main__":
    main()
