"""Shows the full MRI->US chain per patient, not just a Dice number:

  Panel A: the MRI slice itself, with the MedSAM+box-atlas zone label
           (run_zone_model.py's output) overlaid -- this is where the
           zone labels actually come from.
  Panel B: the paired real US B-mode slice (same patient, same
           propagated-label dataset Stage 2(c) trained on), with the
           label warped through Stage 1's affine -- the "pseudo-ground-
           truth" training target.
  Panel C: that same US slice run through the trained Stage 2(c) model
           (generic backbone, best.pth), with ITS predicted zone map.

A and B/C are not the same cross-section in general (different
modalities/grids, no claim of pixel correspondence) -- A just shows the
MRI slice with the most zone-label coverage for that patient, to make
the source labels visible at all. B/C are the same US slice, chosen by
most propagated-label coverage, so B and C ARE directly comparable to
each other.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

import tcia_loader as tl
from run_zone_model import normalize_image
from train_zone_segmentation_head import IMG_SIZE, build_model, percentile_normalize

COLORS = {1: (40, 100, 220), 2: (220, 40, 40), 3: (240, 200, 20), 4: (40, 180, 40)}  # PZ blue, TZ red, urethra yellow, AFMS green
PANEL = 300


def overlay(img_u8, label_map, alpha=0.5):
    base = np.stack([img_u8] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    for cls, color in COLORS.items():
        m = label_map == cls
        out[m] = base[m] * (1 - alpha) + np.array(color) * alpha
    return out.astype(np.uint8)


def to_panel(img_2d_u8, label_2d=None):
    img = Image.fromarray(img_2d_u8 if label_2d is None else overlay(img_2d_u8, label_2d))
    img = img.resize((PANEL, PANEL), Image.BILINEAR)
    return np.array(img)


def pick_mr_series_us_series(pid):
    df = tl.load_biopsy_points(pid)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    mr_series = df.loc[df["Series Instance UID (US)"] == us_series, "Series Instance UID (MRI)"].dropna().unique()[0]
    return mr_series, us_series


def mr_panel(pid):
    mr_series, _ = pick_mr_series_us_series(pid)
    zone_data = np.load(f"outputs/zone_label_mri/{pid}_zone_label.npz")
    zone_label = zone_data["zone_label"]
    mr_img, _ = tl.load_mr_volume(pid, mr_series)
    coverage = (zone_label > 0).reshape(zone_label.shape[0], -1).sum(axis=1)
    z = int(coverage.argmax())
    img_u8 = (normalize_image(mr_img[z]) * 255).clip(0, 255).astype(np.uint8)
    return to_panel(img_u8, zone_label[z]), z


def us_panels(pid, model, device):
    manifest = pd.read_csv("outputs/us_slices_dataset/manifest.csv")
    rows = manifest[manifest["patient"] == pid]
    best_row, best_cov = None, -1
    for _, row in rows.iterrows():
        d = np.load(os.path.join("outputs/us_slices_dataset", row["file"]))
        cov = (d["label"] > 0).sum()
        if cov > best_cov:
            best_cov, best_row, best_label, best_image = cov, row, d["label"], d["image"]
    if best_row is None:
        return None, None, None

    propagated_panel = to_panel(best_image, best_label)

    norm = percentile_normalize(best_image.astype(np.float32))
    image_t = torch.from_numpy(norm)[None, None]
    image_t = torch.nn.functional.interpolate(image_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    image_t = image_t.repeat(1, 3, 1, 1)
    with torch.no_grad():
        logits = model.predict(image_t.to(device), rescale_to=(IMG_SIZE, IMG_SIZE))
        pred = logits.argmax(dim=1)[0].cpu().numpy()
    img_u8 = (image_t[0, 0].numpy() * 255).clip(0, 255).astype(np.uint8)
    pred_panel = to_panel(img_u8, pred)

    return propagated_panel, pred_panel, int(best_row["z"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints/best.pth")
    ap.add_argument("--backbone-checkpoint", default=None)
    ap.add_argument("--patients", nargs="*", default=None,
                     help="defaults to the first 6 patients with a us_slices_dataset entry")
    ap.add_argument("--out-dir", default="outputs/mri_to_us_pipeline_viz")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = pd.read_csv("outputs/us_slices_dataset/manifest.csv")
    patients = args.patients or sorted(manifest["patient"].unique())[:6]
    print(f"{len(patients)} patients: {patients}")

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    for pid in patients:
        try:
            mr_img_panel, mr_z = mr_panel(pid)
            prop_panel, pred_panel, us_z = us_panels(pid, model, args.device)
        except Exception as e:
            print(f"{pid}: SKIPPED ({e})")
            continue
        if prop_panel is None:
            print(f"{pid}: no us_slices_dataset entry, skipped")
            continue

        canvas = Image.new("RGB", (PANEL * 3 + 20, PANEL + 30), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(mr_img_panel), (0, 30))
        canvas.paste(Image.fromarray(prop_panel), (PANEL + 10, 30))
        canvas.paste(Image.fromarray(pred_panel), (PANEL * 2 + 20, 30))
        draw.text((5, 6), f"{pid}: MRI zone label (z={mr_z})", fill=(255, 255, 0))
        draw.text((PANEL + 15, 6), f"paired US, propagated label (z={us_z})", fill=(255, 255, 0))
        draw.text((PANEL * 2 + 25, 6), "paired US, model prediction", fill=(255, 255, 0))
        out_path = os.path.join(args.out_dir, f"{pid}.png")
        canvas.save(out_path)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
