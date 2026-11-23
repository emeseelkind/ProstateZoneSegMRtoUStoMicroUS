"""Stage 3: run the trained Stage 2(c) zone-segmentation model on real
UA OPTIMUM microUS frames (not the TCIA-derived TRUS validation slices
visualize_predictions.py already covers).

Purely qualitative for now, by design: UA_annotated_capsule_v0 only has a
whole-gland mask per case (confirmed via segmentation_info.json: names =
["prostate"]), no zone labels -- there is nothing to compute a Dice/
agreement number against here. Quantitative Stage 3 validation against
PRIMUS's needle-tip-derived zone labels is deliberately deferred -- see
prostatezonesprimus-project memory: that ground truth's own "position
code implies PZ" premise is under open clinician dispute, so an agreement
number against it right now would be uninterpretable (low agreement could
mean the pipeline failed OR the ground truth is wrong, same ambiguity
already had to be ruled out carefully for Stage 1). Visual review first;
only chase the quantitative number once that's resolved.

Source: /project/6106383/shared/UA_annotated_capsule_v0 -- 1125 cases,
each a single real B-mode frame (cine_loop/cine_loop.npy, shape
(1, 833, 1372) uint8) plus a whole-gland-only mask. Picks the first
N case directories (sorted) for a quick qualitative look, not a random
or curated sample.
"""
import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from train_zone_segmentation_head import IMG_SIZE, build_model, percentile_normalize

CAPSULE_ROOT = "/project/6106383/shared/UA_annotated_capsule_v0"
COLORS = {1: (40, 100, 220), 2: (220, 40, 40), 3: (240, 200, 20), 4: (40, 180, 40)}  # PZ blue, TZ red, urethra yellow, AFMS green
CLASS_NAMES = {1: "PZ", 2: "TZ", 3: "urethra", 4: "AFMS"}


def overlay(img_u8, label_map, alpha=0.55):
    base = np.stack([img_u8] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    for cls, color in COLORS.items():
        m = label_map == cls
        out[m] = base[m] * (1 - alpha) + np.array(color) * alpha
    return out.astype(np.uint8)


def load_frame(case_dir):
    npy_path = os.path.join(case_dir, "cine_loop", "cine_loop.npy")
    arr = np.load(npy_path)  # (n_frames, H, W) uint8
    return arr[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints/best.pth",
                     help="the generic-backbone checkpoint (Dice 0.4399) -- the domain-adapted one scored lower, see memory")
    ap.add_argument("--backbone-checkpoint", default=None)
    ap.add_argument("--n-cases", type=int, default=8)
    ap.add_argument("--out-dir", default="outputs/stage3_optimum_viz")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    case_dirs = sorted(
        d for d in glob.glob(os.path.join(CAPSULE_ROOT, "UA-*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "cine_loop", "cine_loop.npy"))
    )
    case_dirs = case_dirs[:args.n_cases]
    print(f"{len(case_dirs)} UA cases selected")

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    for case_dir in case_dirs:
        case_id = os.path.basename(case_dir)
        raw = load_frame(case_dir)  # (H,W) uint8, real size e.g. 833x1372
        norm = percentile_normalize(raw.astype(np.float32))

        image_t = torch.from_numpy(norm)[None, None]  # (1,1,H,W)
        image_t = torch.nn.functional.interpolate(image_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        image_t = image_t.repeat(1, 3, 1, 1)  # (1,3,IMG_SIZE,IMG_SIZE)

        with torch.no_grad():
            logits = model.predict(image_t.to(args.device), rescale_to=(IMG_SIZE, IMG_SIZE))
            pred = logits.argmax(dim=1)[0].cpu().numpy()

        img_u8 = (image_t[0, 0].numpy() * 255).clip(0, 255).astype(np.uint8)
        pred_panel = overlay(img_u8, pred)

        present = sorted(set(pred.flatten().tolist()) & set(CLASS_NAMES))
        label_str = ", ".join(CLASS_NAMES[c] for c in present) if present else "background only"

        canvas = Image.new("RGB", (IMG_SIZE * 2 + 10, IMG_SIZE + 24), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(np.stack([img_u8] * 3, axis=-1)), (0, 24))
        canvas.paste(Image.fromarray(pred_panel), (IMG_SIZE + 10, 24))
        draw.text((5, 4), f"{case_id} (raw)", fill=(255, 255, 0))
        draw.text((IMG_SIZE + 15, 4), f"prediction: {label_str}", fill=(255, 255, 0))
        out_path = os.path.join(args.out_dir, f"{case_id}.png")
        canvas.save(out_path)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
