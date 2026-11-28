"""Linear-elastic FEM stiffness matrix for a tetrahedral mesh (constant-
strain tetrahedron / CST elements), per Khallaghi, Sanchez, Rasoulian et
al. (IEEE TMI 2015), "Statistical Biomechanical Surface Registration:
Application to MR-TRUS Fusion for Prostate Interventions" --
`papers/Statistical_Biomechanical_Surface_Reg_...pdf` -- used here to add
the biomechanical (FEM) term this project's gmm_fem Phase 1 (SSM-only,
Rasoulian et al. 2012) deliberately left out, flagged in CONTINUE_HERE.md
as "Phase 2, not yet designed."

Honest, flagged simplification vs. the paper: the paper meshes the SSM
instance volumetrically with TetGen (which also inserts interior nodes,
needing the paper's own Phi interpolation matrix, Eq 5, to relate surface
displacements to FE node displacements). TetGen's own Python binding
(`pip install tetgen`) failed to build in this environment (unrelated
`libcpupower.so.0` error from a `pyvista` build dependency, not worth
chasing for a single-patient check). Using `scipy.spatial.Delaunay`
instead tetrahedralizes the SSM's own surface points directly, with NO
interior Steiner points added -- every FE node IS a surface point, so
Phi is simply the identity and doesn't need to be built at all. This is
a reasonable approximation for a single-patient demonstrative run on a
gland shape that is not strongly concave, but is NOT the same mesh
quality/validity guarantee TetGen's constrained Delaunay provides (could
in principle include slivers or mesh outside the true gland boundary on
a more concave instance -- not checked for that case).

The paper also notes Young's modulus (E) factors out of the stiffness
matrix and can be absorbed into the registration's beta regularization
weight ("the actual value for Young's modulus has no impact on
registration as long as beta is scaled appropriately") -- so this builds
K with E=1.0 and relies entirely on the caller's beta, matching the
paper's own stated simplification rather than guessing a physical E.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import Delaunay


def tetrahedralize(points):
    """points: (M,3) physical-space SSM points. Returns (M,4) int array of
    tetrahedra (vertex indices into `points`), via Delaunay -- see module
    docstring for why this replaces the paper's TetGen meshing."""
    return Delaunay(points).simplices


def _elasticity_matrix(E, nu):
    """6x6 isotropic linear-elastic material matrix (standard Voigt-
    notation stress-strain relation), from Bonet & Wood (cited by the
    paper, ref [42])."""
    c = E / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((6, 6))
    D[0, 0] = D[1, 1] = D[2, 2] = c * (1 - nu)
    D[0, 1] = D[0, 2] = D[1, 0] = D[1, 2] = D[2, 0] = D[2, 1] = c * nu
    D[3, 3] = D[4, 4] = D[5, 5] = c * (1 - 2 * nu) / 2
    return D


def _element_stiffness(verts, D):
    """verts: (4,3) tetrahedron vertex coordinates. Returns (Ke (12,12),
    volume) for a constant-strain tetrahedron -- shape function gradients
    are constant over the element, from the standard isoparametric
    coefficient matrix C (Bonet & Wood ch. 1)."""
    C = np.hstack([np.ones((4, 1)), verts])  # (4,4): rows [1, x, y, z]
    detC = np.linalg.det(C)
    volume = abs(detC) / 6.0
    if volume < 1e-10:
        return np.zeros((12, 12)), 0.0  # degenerate/near-degenerate tet, contributes ~nothing
    coeffs = np.linalg.inv(C)  # columns: [a_i, b_i, c_i, d_i] s.t. N_i = a_i + b_i x + c_i y + d_i z
    b, c, d = coeffs[1], coeffs[2], coeffs[3]  # each (4,), constant shape-function gradients

    B = np.zeros((6, 12))
    for i in range(4):
        B[:, 3 * i:3 * i + 3] = [
            [b[i], 0, 0],
            [0, c[i], 0],
            [0, 0, d[i]],
            [c[i], b[i], 0],
            [0, d[i], c[i]],
            [d[i], 0, b[i]],
        ]
    Ke = volume * (B.T @ D @ B)
    return Ke, volume


def build_stiffness_matrix(points, nu=0.49, E=1.0):
    """points: (M,3). Returns (K (3M,3M) sparse CSR, tetrahedra (T,4),
    total_volume). DOF ordering: node-major, [x0,y0,z0,x1,y1,z1,...] --
    callers must flatten/reshape (M,3) displacement vectors the same way
    (`u.ravel()` / `u_flat.reshape(M,3)`, both default C-order)."""
    tets = tetrahedralize(points)
    D = _elasticity_matrix(E, nu)
    M = len(points)
    rows, cols, vals = [], [], []
    total_volume = 0.0
    for tet in tets:
        Ke, vol = _element_stiffness(points[tet], D)
        total_volume += vol
        dofs = np.array([3 * n + k for n in tet for k in range(3)])  # (12,)
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(Ke.ravel())
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    K = sp.coo_matrix((vals, (rows, cols)), shape=(3 * M, 3 * M)).tocsr()
    return K, tets, total_volume


if __name__ == "__main__":
    # Self-check: K must be symmetric and positive-semidefinite (zero
    # eigenvalues only for the 6 rigid-body modes -- translation+rotation
    # cost no strain energy, exactly as physically expected).
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(30, 3)) * 10
    K, tets, vol = build_stiffness_matrix(pts)
    print(f"{len(tets)} tetrahedra, total volume {vol:.1f}, K shape {K.shape}")
    asym = abs(K - K.T).max()
    print(f"max asymmetry: {asym:.2e} (should be ~0)")
    eigvals = np.linalg.eigvalsh(K.toarray())
    n_near_zero = (eigvals < 1e-6 * eigvals.max()).sum()
    print(f"smallest eigenvalues: {eigvals[:8].round(4)}")
    print(f"near-zero eigenvalues: {n_near_zero} (should be exactly 6: 3 translation + 3 rotation rigid-body modes)")
