"""Renders actual predicted zone maps from the trained Stage 2(c) model
on real held-out validation slices -- the Dice numbers alone don't show
what the model is actually doing. Needs a GPU (reuses build_model, same
hardcoded cuda-autocast issue noted in train_zone_segmentation_head.py).
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from train_zone_segmentation_head import (
    DATASET_DIR, N_CLASSES, IMG_SIZE, ZoneSliceDataset, patient_split, build_model,
)

COLORS = {1: (40, 100, 220), 2: (220, 40, 40), 3: (240, 200, 20), 4: (40, 180, 40)}  # PZ blue, TZ red, urethra yellow, AFMS green


def overlay(img_u8, label_map, alpha=0.55):
    base = np.stack([img_u8] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    for cls, color in COLORS.items():
        m = label_map == cls
        out[m] = base[m] * (1 - alpha) + np.array(color) * alpha
    return out.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=DATASET_DIR)
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints/best.pth")
    ap.add_argument("--backbone-checkpoint", default=None,
                     help="only needed to rebuild the right architecture; weights get overwritten by --checkpoint anyway")
    ap.add_argument("--n-examples", type=int, default=6)
    ap.add_argument("--out-dir", default="outputs/prediction_viz")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.dataset_dir, "manifest.csv")) as f:
        manifest_rows = list(csv.DictReader(f))
    _, val_patients = patient_split(manifest_rows, val_frac=0.2)
    val_ds = ZoneSliceDataset(val_patients, manifest_rows, dataset_dir=args.dataset_dir)
    print(f"{len(val_ds)} val slices available, visualizing {args.n_examples}")

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    rng = np.random.default_rng(0)
    idxs = rng.choice(len(val_ds), size=min(args.n_examples, len(val_ds)), replace=False)

    for i, idx in enumerate(idxs):
        image_t, label_t = val_ds[idx]
        with torch.no_grad():
            logits = model.predict(image_t[None].to(args.device), rescale_to=(IMG_SIZE, IMG_SIZE))
            pred = logits.argmax(dim=1)[0].cpu().numpy()

        img_u8 = (image_t[0].numpy() * 255).clip(0, 255).astype(np.uint8)  # already normalized to ~[0,1]
        label_np = label_t.numpy()

        gt_panel = overlay(img_u8, label_np)
        pred_panel = overlay(img_u8, pred)

        canvas = Image.new("RGB", (IMG_SIZE * 2 + 10, IMG_SIZE + 24), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(gt_panel), (0, 24))
        canvas.paste(Image.fromarray(pred_panel), (IMG_SIZE + 10, 24))
        draw.text((5, 4), "propagated label (training target)", fill=(255, 255, 0))
        draw.text((IMG_SIZE + 15, 4), "model prediction", fill=(255, 255, 0))
        out_path = os.path.join(args.out_dir, f"example_{i:02d}.png")
        canvas.save(out_path)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
