"""Checks whether the PCA+ICP rigid-init failure found on mu-RegPro
(PCA rotation off by up to 178 deg from ground truth, confirmed 2026-11-26)
also happens on TCIA, using TCIA's own prostate segmentation (DICOM SEG /
STL-rasterized US mask) for the surfaces and its real biopsy tip/base
points (biopsy.xlsx) as ground truth -- same diagnostic structure as the
mu-RegPro check, on a different dataset/scanner/cohort.

Reuses `unigradicon_muregpro/rigid_init.py`'s `pca_init`/`icp_refine`
(dataset-agnostic, take point arrays only) and `gmm_fem/ssm_build.py`'s
`mask_to_surface_points` unchanged -- only TCIA-specific loading
(`tcia_loader.py`) and validation (TCIA's own `warp_mr_mask_to_us`/`dice`
from `fit_point_affine.py`, not the sitk-based mu-RegPro versions, since
TCIA's volumes aren't NIfTI/sitk.Image to begin with) are new.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, "gmm_fem")
from ssm_build import mask_to_surface_points  # noqa: E402

sys.path.insert(0, "unigradicon_muregpro")
from rigid_init import icp_refine, pca_init  # noqa: E402

import tcia_loader as tl  # noqa: E402
from fit_point_affine import dice, extract_point_pairs, warp_mr_mask_to_us  # noqa: E402
from run_zone_model import normalize_image  # noqa: E402


def boundary(mask, thickness=2):
    eroded = ndimage.binary_erosion(mask, iterations=thickness)
    return mask & ~eroded


def to_u8(img_float01):
    return (img_float01 * 255).clip(0, 255).astype(np.uint8)


def kabsch_rigid(src, dst):
    src_c, dst_c = src - src.mean(axis=0), dst - dst.mean(axis=0)
    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = dst.mean(axis=0) - R @ src.mean(axis=0)
    return R, t


def rot_angle_deg(R1, R2):
    cos_theta = np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos_theta))


def to_4x4(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def main():
    patient = "Prostate-MRI-US-Biopsy-0001"
    df = tl.load_biopsy_points(patient)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    mr_series = df.loc[df["Series Instance UID (US)"] == us_series,
                        "Series Instance UID (MRI)"].dropna().unique()[0]
    print(f"{patient}: us_series={us_series[:20]}... mr_series={mr_series[:20]}...")

    mr_mask, mr_affine = tl.load_mr_mask(patient, mr_series, "Prostate")
    us_arr, us_affine, voxel_size = tl.load_us_volume(patient, us_series)
    us_mask = tl.load_us_prostate_mask(patient, us_series, us_arr.shape, us_affine, voxel_size)
    print(f"MR mask {mr_mask.shape} ({mr_mask.sum()} fg vox), US mask {us_mask.shape} ({us_mask.sum()} fg vox)")

    # Ground truth: Kabsch fit directly from real biopsy tip/base point pairs
    # (same data Stage 1's fit_point_affine.py uses -- already validated,
    # Dice 0.870 mean across 30 patients, this project's own strongest result).
    mri_pts, us_pts = extract_point_pairs(df, us_series)
    R_true, t_true = kabsch_rigid(mri_pts, us_pts)
    T_true = to_4x4(R_true, t_true)
    d_true = dice(warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_true), us_mask)
    print(f"\nlandmark (biopsy-point) Kabsch fit: Dice={d_true:.3f} "
          f"(ceiling check -- rigid alignment CAN work well on this patient if init is right)")

    # PCA + ICP, exactly as implemented for mu-RegPro, no landmarks used.
    mr_surface = mask_to_surface_points(mr_mask, mr_affine, n_points=2000)
    us_surface = mask_to_surface_points(us_mask, us_affine, n_points=2000)
    R_pca, t_pca = pca_init(mr_surface, us_surface)
    T_pca = to_4x4(R_pca, t_pca)
    d_pca = dice(warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_pca), us_mask)
    angle_pca = rot_angle_deg(R_pca, R_true)
    print(f"\nPCA init only: Dice={d_pca:.3f}, rotation error vs. landmark ground truth = {angle_pca:.1f} deg")

    R_icp, t_icp = icp_refine(mr_surface, us_surface, R_pca, t_pca, n_iters=30)
    T_icp = to_4x4(R_icp, t_icp)
    warped_icp = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_icp)
    d_icp = dice(warped_icp, us_mask)
    angle_icp = rot_angle_deg(R_icp, R_true)
    print(f"PCA + ICP (paper's full method): Dice={d_icp:.3f}, "
          f"rotation error vs. landmark ground truth = {angle_icp:.1f} deg")

    # Visual check: same convention as show_paired_mri_us.py (white = true US
    # gland, colored = a warped-MR-gland outline on the SAME US slice -- the
    # two outlines' overlap on the real image IS what the Dice numbers above
    # are summarizing, not an abstract claim.
    warped_landmark = warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_true)
    us_img = us_arr.astype(np.float32)
    us_z = int(us_mask.reshape(us_mask.shape[0], -1).sum(axis=1).argmax())

    def panel(warped_mask, label_color, label_text):
        img = np.stack([to_u8(normalize_image(us_img[us_z]))] * 3, axis=-1)
        img[boundary(us_mask[us_z])] = (255, 255, 255)
        img[boundary(warped_mask[us_z])] = label_color
        im = Image.fromarray(img).resize((420, 420))
        draw = ImageDraw.Draw(im)
        draw.text((5, 5), label_text, fill=(255, 255, 0))
        draw.text((5, 400), f"Dice={dice(warped_mask, us_mask):.3f}", fill=(255, 255, 0))
        return im

    panels = [
        panel(warped_landmark, (255, 140, 0), "landmark Kabsch fit (ceiling)"),
        panel(warped_pca := warp_mr_mask_to_us(mr_mask, mr_affine, us_mask.shape, us_affine, T_pca),
              (0, 200, 255), "PCA init only"),
        panel(warped_icp, (0, 255, 100), "PCA + ICP (paper's method)"),
    ]
    canvas = Image.new("RGB", (420 * 3 + 20, 420 + 40), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), f"{patient}: US slice z={us_z}, white = true US gland boundary in every panel", fill=(255, 255, 0))
    for i, p in enumerate(panels):
        canvas.paste(p, (i * 430, 40))
    os.makedirs("outputs/paper_rigid_tcia_check", exist_ok=True)
    out_path = f"outputs/paper_rigid_tcia_check/{patient}.png"
    canvas.save(out_path)
    print(f"\nsaved visual comparison: {out_path}")


if __name__ == "__main__":
    main()
