"""Extends the pipeline with a second, much simpler independent PZ
estimate: @ken's column-wise probe-side-band rule (`Geometric
peripheral-zone band replication protocol.md`, already implemented and
validated against 16 real cores in
`../ProstateZonesPRIMUS/kenband_rule.py` -- reused here via `pz_band`,
not reimplemented). Zero learned parameters, zero fitting: for each
image column with gland, the band is the probe-side fraction f (default
0.4) of that column's own vertical gland extent.

Reuses Guo's prostate mask (`Guo-Obed-prostatemasks-2026Jun8`, already
wired into `run_stage3_with_guo_masks.py`) as the gland mask `g` directly
-- `pz_band` only needs a 2D boolean mask, so this skips re-running
MicroSegNet (kenband_rule.py's own Step 1) entirely; Guo's mask is the
same kind of real, human-sourced prostate boundary MicroSegNet's output
would approximate, just already in hand.

Probe side: `pz_band`'s default `probe="bottom"` matches PRIMUS's own
empirical finding (`calibrate_band_prior.py`, 2026-11-20) that near-probe
= bottom rows of the raw, as-stored OPTIMUM capsule frame -- same frame
source (`CAPSULE_ROOT`) used here, so no new orientation check needed.

This is NOT the dropped PRIMUS probabilistic combination (needle-geometry
anatomical prior + concept refinement) -- that used learned/fitted
densities from needle-track data and the comparison wasn't working well.
This is a completely different, zero-parameter geometric rule -- worth
comparing independently rather than lumping in with that result.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from train_zone_segmentation_head import IMG_SIZE, build_model, percentile_normalize

sys.path.insert(0, "/home/emese/projects/aip-medilab/emese/ProstateZonesPRIMUS")
from kenband_rule import pz_band  # noqa: E402

CAPSULE_ROOT = "/project/6106383/shared/UA_annotated_capsule_v0"
GUO_PROSTATE_ROOT = "/project/6106383/shared/Guo-Obed-prostatemasks-2026Jun8/UA"
OURS_COLOR = (40, 100, 220)
KENBAND_COLOR = (0, 200, 0)
BOTH_COLOR = (230, 220, 0)


def predict_native(model, raw_f32, native_shape, device):
    norm = percentile_normalize(raw_f32)
    image_t = torch.from_numpy(norm)[None, None]
    image_t = torch.nn.functional.interpolate(image_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    image_t = image_t.repeat(1, 3, 1, 1)
    with torch.no_grad():
        logits = model.predict(image_t.to(device), rescale_to=native_shape)
        pred = logits.argmax(dim=1)[0].cpu().numpy()
    return pred


def draw_boundary(img_rgb_arr, binary_mask, color, thickness=2):
    eroded = ndimage.binary_erosion(binary_mask, iterations=thickness)
    boundary = binary_mask & ~eroded
    out = img_rgb_arr.copy()
    out[boundary] = color
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints_rowaxis/best.pth")
    ap.add_argument("--backbone-checkpoint", default=None)
    ap.add_argument("--band-fraction", type=float, default=0.4)
    ap.add_argument("--n-cases", type=int, default=8)
    ap.add_argument("--out-dir", default="outputs/kenband_comparison")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cases = sorted(os.path.basename(d) for d in glob.glob(os.path.join(GUO_PROSTATE_ROOT, "UA-*"))
                    if os.path.exists(os.path.join(d, "mask.png")))[: args.n_cases]
    print(f"{len(cases)} cases: {cases}")

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    ious = []
    for case in cases:
        raw = np.load(os.path.join(CAPSULE_ROOT, case, "cine_loop", "cine_loop.npy"))[0]
        prostate_mask = np.array(Image.open(os.path.join(GUO_PROSTATE_ROOT, case, "mask.png"))) > 0

        pred = predict_native(model, raw.astype(np.float32), raw.shape, args.device)
        our_pz = (pred == 1) & prostate_mask

        band = pz_band(prostate_mask, f=args.band_fraction, probe="bottom")

        raw_rgb = np.stack([raw] * 3, axis=-1)
        panel_ours = raw_rgb.copy()
        panel_ours[our_pz] = (panel_ours[our_pz] * 0.45 + np.array(OURS_COLOR) * 0.55).astype(np.uint8)
        panel_ours = draw_boundary(panel_ours, prostate_mask, (255, 255, 255), thickness=2)

        panel_band = raw_rgb.copy()
        panel_band[band] = (panel_band[band] * 0.45 + np.array(KENBAND_COLOR) * 0.55).astype(np.uint8)
        panel_band = draw_boundary(panel_band, prostate_mask, (255, 255, 255), thickness=2)

        both = our_pz & band
        only_ours = our_pz & ~band
        only_band = band & ~our_pz
        panel_agree = raw_rgb.copy()
        panel_agree[only_ours] = (panel_agree[only_ours] * 0.4 + np.array(OURS_COLOR) * 0.6).astype(np.uint8)
        panel_agree[only_band] = (panel_agree[only_band] * 0.4 + np.array(KENBAND_COLOR) * 0.6).astype(np.uint8)
        panel_agree[both] = (panel_agree[both] * 0.3 + np.array(BOTH_COLOR) * 0.7).astype(np.uint8)
        panel_agree = draw_boundary(panel_agree, prostate_mask, (255, 255, 255), thickness=2)

        union = (our_pz | band).sum()
        iou = both.sum() / union if union > 0 else float("nan")
        ious.append(iou)

        h, w = raw.shape
        canvas = Image.new("RGB", (w * 3 + 20, h + 30), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(panel_ours), (0, 30))
        canvas.paste(Image.fromarray(panel_band), (w + 10, 30))
        canvas.paste(Image.fromarray(panel_agree), (w * 2 + 20, 30))
        draw.text((5, 6), "this project: model PZ (blue)", fill=(255, 255, 0))
        draw.text((w + 15, 6), f"ken's band, f={args.band_fraction:g} (green)", fill=(255, 255, 0))
        draw.text((w * 2 + 25, 6), f"agreement (yellow=both), IoU={iou:.3f}", fill=(255, 255, 0))
        out_path = os.path.join(args.out_dir, f"{case}.png")
        canvas.save(out_path)
        print(f"{case}: PZ IoU={iou:.3f} ours_px={our_pz.sum()} band_px={band.sum()} -> saved {out_path}")

    print(f"\nmean IoU across {len(ious)} cases: {np.mean(ious):.3f}")


if __name__ == "__main__":
    main()
