"""Quick test (no retraining): does degrading real UA microUS frames to
the Stage 2(c) model's training-domain resolution (see
resolution_match.py) change its predictions? Reuses the existing
best.pth checkpoint as-is. Produces, per case, a 2x2 grid: raw image /
raw prediction (top), resolution-matched image / its prediction (bottom).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from resolution_match import match_resolution
from train_zone_segmentation_head import IMG_SIZE, build_model, percentile_normalize

CAPSULE_ROOT = "/project/6106383/shared/UA_annotated_capsule_v0"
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
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints/best.pth")
    ap.add_argument("--backbone-checkpoint", default=None)
    ap.add_argument("--n-cases", type=int, default=8)
    ap.add_argument("--out-dir", default="outputs/stage3_resolution_match_viz")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    case_dirs = sorted(
        d for d in glob.glob(os.path.join(CAPSULE_ROOT, "UA-*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "cine_loop", "cine_loop.npy"))
    )[: args.n_cases]
    print(f"{len(case_dirs)} UA cases selected")

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    for case_dir in case_dirs:
        case_id = os.path.basename(case_dir)
        raw = np.load(os.path.join(case_dir, "cine_loop", "cine_loop.npy"))[0].astype(np.float32)
        with open(os.path.join(case_dir, "cine_loop", "acquisition_metadata.json")) as f:
            meta = json.load(f)
        pixel_size_mm = 1.0 / float(meta["pixelsPerMm"])

        matched = match_resolution(raw, pixel_size_mm)

        img_raw_u8, pred_raw = predict(model, raw, args.device)
        img_matched_u8, pred_matched = predict(model, matched, args.device)

        panel_raw_img = np.stack([img_raw_u8] * 3, axis=-1)
        panel_raw_pred = overlay(img_raw_u8, pred_raw)
        panel_matched_img = np.stack([img_matched_u8] * 3, axis=-1)
        panel_matched_pred = overlay(img_matched_u8, pred_matched)

        canvas = Image.new("RGB", (IMG_SIZE * 2 + 10, IMG_SIZE * 2 + 50), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(panel_raw_img), (0, 24))
        canvas.paste(Image.fromarray(panel_raw_pred), (IMG_SIZE + 10, 24))
        canvas.paste(Image.fromarray(panel_matched_img), (0, IMG_SIZE + 48))
        canvas.paste(Image.fromarray(panel_matched_pred), (IMG_SIZE + 10, IMG_SIZE + 48))
        draw.text((5, 4), f"{case_id}: raw (native 25MHz res)", fill=(255, 255, 0))
        draw.text((IMG_SIZE + 15, 4), "prediction (raw)", fill=(255, 255, 0))
        draw.text((5, IMG_SIZE + 28), "resolution-matched to 6.5MHz", fill=(255, 255, 0))
        draw.text((IMG_SIZE + 15, IMG_SIZE + 28), "prediction (matched)", fill=(255, 255, 0))
        out_path = os.path.join(args.out_dir, f"{case_id}.png")
        canvas.save(out_path)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
