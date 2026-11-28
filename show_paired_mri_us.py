"""Shows the actual evidence behind Stage 1's registration Dice (0.870
mean): the real MRI slice next to the real paired US slice, with the
US panel carrying BOTH the true US-space gland boundary (white, from
the STL surface) and the MRI gland boundary warped through the fitted
affine (orange) -- how well those two outlines overlap on the real
image IS the registration quality, not an abstract number.

MRI and US panels are each picked at their own best-gland-coverage
slice independently (different z, different physical cross-section --
no claim of pixel correspondence, same caveat as
visualize_mri_to_us_pipeline.py); the overlap being judged is between
the two OUTLINES on the single US panel, which both live on the exact
same US image and ARE directly comparable to each other.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import tcia_loader as tl
from run_zone_model import normalize_image


def boundary(mask, thickness=2):
    eroded = ndimage.binary_erosion(mask, iterations=thickness)
    return mask & ~eroded


def to_u8(img_float01):
    return (img_float01 * 255).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patient", nargs="?", default="Prostate-MRI-US-Biopsy-0001")
    ap.add_argument("--out-dir", default="outputs/paired_mri_us_examples")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    pid = args.patient

    affine_data = np.load(f"outputs/affine_reg/{pid}_affine_fit.npz")
    mr_mask, us_mask, warped = affine_data["mr_mask"], affine_data["us_mask"], affine_data["warped"]
    dice = float(affine_data["dice"])

    df = tl.load_biopsy_points(pid)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    mr_series = df.loc[df["Series Instance UID (US)"] == us_series, "Series Instance UID (MRI)"].dropna().unique()[0]

    mr_img, _ = tl.load_mr_volume(pid, mr_series)
    us_img, _, _ = tl.load_us_volume(pid, us_series)

    mr_z = int((mr_mask > 0).reshape(mr_mask.shape[0], -1).sum(axis=1).argmax())
    us_z = int((us_mask > 0).reshape(us_mask.shape[0], -1).sum(axis=1).argmax())

    mr_panel = np.stack([to_u8(normalize_image(mr_img[mr_z]))] * 3, axis=-1)
    mr_panel[boundary(mr_mask[mr_z])] = (255, 255, 255)

    us_panel = np.stack([to_u8(normalize_image(us_img[us_z].astype(np.float32)))] * 3, axis=-1)
    us_panel[boundary(us_mask[us_z])] = (255, 255, 255)       # true US-space gland boundary
    us_panel[boundary(warped[us_z])] = (255, 140, 0)          # MR gland warped through Stage 1 affine

    mr_im = Image.fromarray(mr_panel).resize((420, 420))
    us_im = Image.fromarray(us_panel).resize((420, 420))

    canvas = Image.new("RGB", (420 * 2 + 10, 420 + 50), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(mr_im, (0, 40))
    canvas.paste(us_im, (430, 40))
    draw.text((5, 6), f"{pid}: MRI slice (z={mr_z}), gland boundary (white)", fill=(255, 255, 0))
    draw.text((435, 6), f"paired real US slice (z={us_z}, Dice={dice:.3f})", fill=(255, 255, 0))
    draw.text((435, 24), "white = true US gland, orange = MRI warped via Stage 1 affine", fill=(255, 255, 0))
    out_path = os.path.join(args.out_dir, f"{pid}.png")
    canvas.save(out_path)
    print(f"saved {out_path} (Dice={dice:.3f}, mr_z={mr_z}, us_z={us_z})")


if __name__ == "__main__":
    main()
