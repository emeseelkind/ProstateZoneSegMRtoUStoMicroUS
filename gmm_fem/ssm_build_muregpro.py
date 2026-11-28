"""Builds a population SSM of the MR gland surface from mu-RegPro's own 65
training-split cases (NOT TCIA) -- a fresh build on its own cohort, rather
than reusing the TCIA-trained SSM (`outputs/gmm_fem/ssm.npz`), since mu-RegPro
is a different scanner/cohort and a fresh build on matched train/val cases
is the fairer comparison against the US-multiGradICON reproduction (also
trained on mu-RegPro's own 65-case train split).

Reuses `ssm_build.py`'s dataset-agnostic EM/PCA core
(`build_ssm_from_shapes`) and `mask_to_surface_points`; only the data
loading (via `muregpro_loader.py`, not `tcia_loader.py`) is new.

Output: outputs/gmm_fem/ssm_muregpro.npz (same schema as ssm.npz).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssm_build import build_ssm_from_shapes, mask_to_surface_points  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import muregpro_loader as ml  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "gmm_fem")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-points-per-shape", type=int, default=1000)
    ap.add_argument("--n-mean-points", type=int, default=800)
    ap.add_argument("--n-em-iters", type=int, default=6)
    ap.add_argument("--cases", nargs="*", default=None, help="subset for smoke testing")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    cases = args.cases or ml.list_cases("train")
    print(f"building SSM from {len(cases)} mu-RegPro train cases", flush=True)

    training_shapes, used_cases = [], []
    for i, case_id in enumerate(cases):
        mask, affine = ml.gland_mask(case_id, "train", "mr")
        pts = mask_to_surface_points(mask, affine, n_points=args.n_points_per_shape)
        training_shapes.append(pts)
        used_cases.append(case_id)
        if (i + 1) % 10 == 0:
            print(f"  extracted {i + 1}/{len(cases)} surfaces so far", flush=True)

    Z, modes, eigvals, used = build_ssm_from_shapes(
        training_shapes, used_cases, n_mean_points=args.n_mean_points, n_em_iters=args.n_em_iters,
    )
    out_path = os.path.join(OUT_DIR, "ssm_muregpro.npz")
    np.savez(out_path, mean_shape=Z, modes=modes, eigenvalues=eigvals, used_patients=np.array(used))
    print(f"saved {out_path}: mean_shape {Z.shape}, modes {modes.shape}, "
          f"{len(eigvals)} nonzero modes, built from {len(used)} cases")


if __name__ == "__main__":
    main()
