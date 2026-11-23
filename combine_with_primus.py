"""Combines this project's MRI->US->microUS zone prediction with
ProstateZonesPRIMUS's independent PZ-probability estimate, on the SAME
real UA cases -- two methods that share no data or method in common:

- This project: MedSAM zone model (trained on ProstateX MRI) -> box atlas
  -> Stage 1 affine registration -> propagated label -> Stage 2(c)
  segmentation head, learned entirely from TRUS image appearance.
- PRIMUS: P_anat(PZ | h, r), a contrastive density fit directly from real
  biopsy needle-track tip/base coordinates on OPTIMUM cases (no MRI, no
  TRUS, no learned image model at all) + local PRI-MUS concept-mask
  refinement.

If the two agree spatially on where PZ is, that's two independent lines
of evidence pointing the same way. Disagreement is also informative --
it's a live clue about which (or both) is wrong, not something to average
away.

Must be run with PRIMUS's own predictions already generated for the same
cases (`python pz_predict_v2.py <cases...>` from ../ProstateZonesPRIMUS)
-- this script only reads PRIMUS's saved .npy outputs, it does not
recompute them.
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from train_zone_segmentation_head import IMG_SIZE, build_model, percentile_normalize

PRIMUS_DIR = "/project/6106383/emese/ProstateZonesPRIMUS/outputs/predictions_v2"
CAPSULE_ROOT = "/project/6106383/shared/UA_annotated_capsule_v0"
PZ_COLOR_OURS = (40, 100, 220)  # matches this project's PZ overlay color elsewhere


def our_pz_mask(model, raw_f32, native_shape, device):
    norm = percentile_normalize(raw_f32)
    image_t = torch.from_numpy(norm)[None, None]
    image_t = torch.nn.functional.interpolate(image_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    image_t = image_t.repeat(1, 3, 1, 1)
    with torch.no_grad():
        logits = model.predict(image_t.to(device), rescale_to=native_shape)
        pred = logits.argmax(dim=1)[0].cpu().numpy()
    return pred == 1  # class 1 = PZ


def draw_boundary(img_rgb, binary_mask, color, thickness=2):
    eroded = ndimage.binary_erosion(binary_mask, iterations=thickness)
    boundary = binary_mask & ~eroded
    out = np.array(img_rgb)
    out[boundary] = color
    return out


def primus_heat_overlay(frame_u8, prob_map):
    base = Image.fromarray(frame_u8).convert("RGB")
    prob_u8 = (np.clip(prob_map, 0, 1) * 255).astype(np.uint8)
    heat = np.zeros((*prob_u8.shape, 4), dtype=np.uint8)
    heat[..., 0] = prob_u8
    heat[..., 2] = 255 - prob_u8
    heat[..., 3] = 140
    overlay = Image.fromarray(heat, mode="RGBA")
    return np.array(Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints_rowaxis/best.pth",
                     help="defaults to the row-axis-retrained checkpoint, this project's current best")
    ap.add_argument("--backbone-checkpoint", default=None)
    ap.add_argument("--primus-mode", choices=["prior_anat", "refined_logodds", "refined_capped"], default="refined_capped")
    ap.add_argument("--out-dir", default="outputs/combined_with_primus")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    for case in args.cases:
        raw = np.load(os.path.join(CAPSULE_ROOT, case, "cine_loop", "cine_loop.npy"))[0]
        primus_path = os.path.join(PRIMUS_DIR, f"{case}_{args.primus_mode}.npy")
        if not os.path.exists(primus_path):
            print(f"{case}: SKIPPED, no PRIMUS prediction at {primus_path} "
                  f"(run pz_predict_v2.py on it first)")
            continue
        primus_map = np.load(primus_path)
        if primus_map.shape != raw.shape:
            print(f"{case}: SKIPPED, shape mismatch ours={raw.shape} primus={primus_map.shape}")
            continue

        ours_pz = our_pz_mask(model, raw.astype(np.float32), raw.shape, args.device)
        primus_pz = primus_map >= 0.5

        raw_rgb = np.stack([raw] * 3, axis=-1)

        panel_ours = raw_rgb.copy()
        panel_ours[ours_pz] = (panel_ours[ours_pz] * 0.45 + np.array(PZ_COLOR_OURS) * 0.55).astype(np.uint8)
        panel_ours = draw_boundary(panel_ours, ours_pz, (255, 255, 0), thickness=2)

        panel_primus = primus_heat_overlay(raw, primus_map)
        panel_primus = draw_boundary(panel_primus, primus_pz, (0, 255, 0), thickness=2)

        panel_agreement = raw_rgb.copy()
        both = ours_pz & primus_pz
        only_ours = ours_pz & ~primus_pz
        only_primus = primus_pz & ~ours_pz
        panel_agreement[only_ours] = (panel_agreement[only_ours] * 0.4 + np.array(PZ_COLOR_OURS) * 0.6).astype(np.uint8)
        panel_agreement[only_primus] = (panel_agreement[only_primus] * 0.4 + np.array((0, 200, 0)) * 0.6).astype(np.uint8)
        panel_agreement[both] = (panel_agreement[both] * 0.3 + np.array((230, 220, 0)) * 0.7).astype(np.uint8)

        union = (ours_pz | primus_pz).sum()
        iou = both.sum() / union if union > 0 else float("nan")

        h, w = raw.shape
        canvas = Image.new("RGB", (w * 3 + 20, h + 30), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(panel_ours), (0, 30))
        canvas.paste(Image.fromarray(panel_primus), (w + 10, 30))
        canvas.paste(Image.fromarray(panel_agreement), (w * 2 + 20, 30))
        draw.text((5, 6), "this project: MRI-chain PZ (row-axis model)", fill=(255, 255, 0))
        draw.text((w + 15, 6), f"PRIMUS: needle-geometry PZ ({args.primus_mode})", fill=(255, 255, 0))
        draw.text((w * 2 + 25, 6), f"agreement (blue=ours only, green=PRIMUS only, yellow=both), IoU={iou:.3f}", fill=(255, 255, 0))
        out_path = os.path.join(args.out_dir, f"{case}.png")
        canvas.save(out_path)
        print(f"{case}: PZ IoU={iou:.3f} ours_px={ours_pz.sum()} primus_px={primus_pz.sum()} -> saved {out_path}")


if __name__ == "__main__":
    main()
