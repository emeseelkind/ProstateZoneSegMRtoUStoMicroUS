"""The most literal visualization of Stage 1's point-affine registration:
the actual biopsy tip/base point correspondences it was fit from, drawn
directly on the real images -- not just the downstream boundary-overlap
effect (show_paired_mri_us.py already covers that).

For a representative US slice (most points land near it): draws the
TRUE US-space point location (yellow) next to the PREDICTED US location
(cyan) obtained by mapping that same core's MRI-space point through the
fitted affine -- the distance between yellow and cyan dots on a single
real image IS the leave-one-out residual (already reported in mm by
fit_point_affine.py), made visible instead of just a number.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

import tcia_loader as tl
from fit_point_affine import extract_point_pairs, apply_affine
from run_zone_model import normalize_image


def phys_to_vox(affine, phys_pts):
    n = phys_pts.shape[0]
    h = np.hstack([phys_pts, np.ones((n, 1))])
    return (np.linalg.inv(affine) @ h.T).T[:, :3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patient", nargs="?", default="Prostate-MRI-US-Biopsy-0001")
    ap.add_argument("--out-dir", default="outputs/paired_mri_us_examples")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    pid = args.patient

    affine_data = np.load(f"outputs/affine_reg/{pid}_affine_fit.npz")
    fitted_affine, dice = affine_data["affine"], float(affine_data["dice"])

    df = tl.load_biopsy_points(pid)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    mr_series = df.loc[df["Series Instance UID (US)"] == us_series, "Series Instance UID (MRI)"].dropna().unique()[0]
    mri_pts, us_pts_true = extract_point_pairs(df, us_series)
    print(f"{len(mri_pts)} tip+base point pairs")

    us_pts_pred = apply_affine(fitted_affine, mri_pts)
    residuals = np.linalg.norm(us_pts_pred - us_pts_true, axis=1)
    print(f"residual (mm) over these points: mean={residuals.mean():.2f} median={np.median(residuals):.2f}")

    _, us_affine, _ = tl.load_us_volume(pid, us_series)
    us_vox_true = phys_to_vox(us_affine, us_pts_true)
    us_vox_pred = phys_to_vox(us_affine, us_pts_pred)

    # pick the US frame with the most points landing near it
    z_candidates = np.round(us_vox_true[:, 0]).astype(int)
    z = int(np.bincount(z_candidates[(z_candidates >= 0)]).argmax())
    near = np.abs(np.round(us_vox_true[:, 0]).astype(int) - z) <= 15
    print(f"showing US frame z={z}, {near.sum()} points within +/-15 frames of it")

    us_img, _, _ = tl.load_us_volume(pid, us_series)
    img_u8 = (normalize_image(us_img[z].astype(np.float32)) * 255).clip(0, 255).astype(np.uint8)
    canvas = Image.fromarray(np.stack([img_u8] * 3, axis=-1)).resize((600, 600), Image.BILINEAR)
    scale = 600 / img_u8.shape[0]
    draw = ImageDraw.Draw(canvas)

    r = 5
    for i in np.nonzero(near)[0]:
        ty, tx = us_vox_true[i, 1] * scale, us_vox_true[i, 2] * scale
        py, px = us_vox_pred[i, 1] * scale, us_vox_pred[i, 2] * scale
        draw.line([(tx, ty), (px, py)], fill=(150, 150, 150), width=1)
        draw.ellipse([tx - r, ty - r, tx + r, ty + r], fill=(255, 230, 0))   # true US point
        draw.ellipse([px - r, py - r, px + r, py + r], fill=(0, 220, 255))  # affine-predicted point

    draw.text((5, 5), f"{pid}: yellow=true US point, cyan=affine-predicted (from MRI), frame z={z}", fill=(255, 255, 255))
    draw.text((5, 22), f"mean residual over all {len(mri_pts)} points: {residuals.mean():.2f}mm (gland Dice={dice:.3f})", fill=(255, 255, 255))
    out_path = os.path.join(args.out_dir, f"{pid}_point_correspondences.png")
    canvas.save(out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
