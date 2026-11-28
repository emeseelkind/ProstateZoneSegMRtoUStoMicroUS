"""Pure geometry check for extract_us_slices.py's new `--axis` option --
no model involved. Renders native frame-axis slices (square, the
original behavior) next to row-axis slices (rectangular) at their TRUE
physical aspect ratio (not stretched to a square canvas, unlike the
other visualize_* scripts here -- the whole point is to see the
real FOV shape), for direct visual comparison against a real UA linear
frame's own aspect ratio.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

import tcia_loader as tl

MIN_LABELED_FRACTION = 0.05


def normalize_u8(img):
    lo, hi = np.percentile(img, [0.5, 99.5])
    img = np.clip(img, lo, hi)
    return ((img - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)


def best_slice(zone_label_us, axis_idx):
    n = zone_label_us.shape[axis_idx]
    best_z, best_cov = 0, -1
    for z in range(n):
        cov = (np.take(zone_label_us, z, axis=axis_idx) > 0).sum()
        if cov > best_cov:
            best_z, best_cov = z, cov
    return best_z


def to_physical_image(arr2d, s_mm, target_long_side=320):
    h, w = arr2d.shape
    scale = target_long_side / max(h, w)
    img = Image.fromarray(arr2d).resize((max(int(w * scale), 1), max(int(h * scale), 1)), Image.BILINEAR)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="*", default=["Prostate-MRI-US-Biopsy-0001", "Prostate-MRI-US-Biopsy-0002"])
    ap.add_argument("--out-dir", default="outputs/axis_slicing_comparison")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ua_example = np.load("/project/6106383/shared/UA_annotated_capsule_v0/UA-003-005/cine_loop/cine_loop.npy")[0]
    ua_img = to_physical_image(normalize_u8(ua_example.astype(np.float32)), s_mm=1 / 29.774)

    for pid in args.patients:
        zone_data = np.load(f"outputs/zone_label_us/{pid}_zone_label_us.npz")
        zone_label_us = zone_data["zone_label_us"]
        df = tl.load_biopsy_points(pid)
        us_series = df["Series Instance UID (US)"].value_counts().idxmax()
        us_arr, us_affine, s = tl.load_us_volume(pid, us_series)

        z_frame = best_slice(zone_label_us, axis_idx=0)
        z_row = best_slice(zone_label_us, axis_idx=1)
        frame_img = to_physical_image(normalize_u8(us_arr[z_frame].astype(np.float32)), s)
        row_img = to_physical_image(normalize_u8(np.take(us_arr, z_row, axis=1).astype(np.float32)), s)

        max_h = max(frame_img.height, row_img.height, ua_img.height) + 30
        total_w = frame_img.width + row_img.width + ua_img.width + 40
        canvas = Image.new("RGB", (total_w, max_h), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        x = 0
        for img, label in [
            (frame_img, f"native frame-axis (square, {frame_img.width}x{frame_img.height}px)"),
            (row_img, f"row-axis (rect, {row_img.width}x{row_img.height}px)"),
            (ua_img, f"real UA linear frame ({ua_img.width}x{ua_img.height}px)"),
        ]:
            canvas.paste(img.convert("RGB"), (x, 28))
            draw.text((x + 2, 4), label, fill=(255, 255, 0))
            x += img.width + 20
        out_path = os.path.join(args.out_dir, f"{pid}.png")
        canvas.save(out_path)
        print(f"saved {out_path} (frame z={z_frame}, row z={z_row})")


if __name__ == "__main__":
    main()
