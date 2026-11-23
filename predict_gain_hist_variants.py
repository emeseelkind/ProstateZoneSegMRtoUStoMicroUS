"""Runs the row-axis checkpoint on the 3 variants gain_histogram_match.py
produced for one case (raw / gain-matched / gain+histogram-matched),
side by side, to see the effect before testing on more cases."""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from train_zone_segmentation_head import IMG_SIZE, build_model, percentile_normalize

COLORS = {1: (40, 100, 220), 2: (220, 40, 40), 3: (240, 200, 20), 4: (40, 180, 40)}


def overlay(img_u8, label_map, alpha=0.55):
    base = np.stack([img_u8] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    for cls, color in COLORS.items():
        m = label_map == cls
        out[m] = base[m] * (1 - alpha) + np.array(color) * alpha
    return out.astype(np.uint8)


def predict(model, raw_f32, device):
    norm = percentile_normalize(raw_f32)
    image_t = torch.from_numpy(norm)[None, None]
    image_t = torch.nn.functional.interpolate(image_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    image_t = image_t.repeat(1, 3, 1, 1)
    with torch.no_grad():
        logits = model.predict(image_t.to(device), rescale_to=(IMG_SIZE, IMG_SIZE))
        pred = logits.argmax(dim=1)[0].cpu().numpy()
    img_u8 = (image_t[0, 0].numpy() * 255).clip(0, 255).astype(np.uint8)
    return img_u8, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default="UA-003-005")
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints_rowaxis/best.pth")
    ap.add_argument("--backbone-checkpoint", default=None)
    ap.add_argument("--variants-dir", default="outputs/gain_hist_match")
    ap.add_argument("--out-dir", default="outputs/gain_hist_match")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    data = np.load(os.path.join(args.variants_dir, f"{args.case}_variants.npz"))
    variants = [("raw", data["raw"]), ("gain-matched", data["gain_only"]), ("gain+hist-matched", data["gain_and_hist"])]

    panels = []
    for name, img in variants:
        img_u8, pred = predict(model, img.astype(np.float32), args.device)
        panels.append((name, img_u8, pred))

    w = h = IMG_SIZE
    canvas = Image.new("RGB", (w * len(panels) + 10 * (len(panels) - 1), h * 2 + 50), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, (name, img_u8, pred) in enumerate(panels):
        x = i * (w + 10)
        canvas.paste(Image.fromarray(np.stack([img_u8] * 3, axis=-1)), (x, 24))
        canvas.paste(Image.fromarray(overlay(img_u8, pred)), (x, h + 48))
        draw.text((x + 2, 4), name, fill=(255, 255, 0))
        draw.text((x + 2, h + 28), "prediction", fill=(255, 255, 0))
    out_path = os.path.join(args.out_dir, f"{args.case}_prediction_comparison.png")
    canvas.save(out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
