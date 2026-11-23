"""Stage 3, with Guo's own prostate + needle segmentation added into the
pipeline:

- Prostate mask: `Guo-Obed-prostatemasks-2026Jun8/UA/<case>/mask.png`
  (binary, 833x1372, pixel-identical to the capsule's own cine frame --
  confirmed directly, not assumed). The zone prediction is clipped to
  this mask: any pixel the model predicts a zone for OUTSIDE the real
  prostate boundary is forced back to background. This matters because
  nothing before this constrained the model that way -- the box-atlas/
  affine/propagation chain all operate inside an MRI-derived gland mask,
  but the Stage 2(c) US-image model itself has no such constraint and
  can paint zone classes anywhere in the frame (background tissue,
  rectal wall, etc.) if its own learned decision boundary says so.
- Needle mask: `UA_annotated_needles/<prefix>/<case>/needle_mask_full.png`
  (binary, same resolution) -- the FULL inferred biopsy trajectory, not
  just the sampled tip (see ProstateZonesPRIMUS's own finding on this
  exact mask: it's a trajectory line, not a localized target). Drawn
  here purely for visual context (where the needle crossed relative to
  the predicted zones), not used to constrain or validate the
  prediction -- the PRIMUS-style quantitative combination was tried and
  dropped.

Only cases present in BOTH `Guo-Obed-prostatemasks-2026Jun8` (137 UA
cases) and `UA_annotated_needles` (1118 cases; confirmed the former is a
full subset of the latter) have a Guo prostate mask -- this script skips
any case missing one rather than falling back to the capsule's own
`segmentation.npy`, so the masking source is always the intended one.
"""
import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from train_zone_segmentation_head import IMG_SIZE, build_model, percentile_normalize

CAPSULE_ROOT = "/project/6106383/shared/UA_annotated_capsule_v0"
GUO_PROSTATE_ROOT = "/project/6106383/shared/Guo-Obed-prostatemasks-2026Jun8/UA"
NEEDLE_ROOT = "/datasets/exactvu_pca/OPTIMUM/processed/UA_annotated_needles"
COLORS = {1: (40, 100, 220), 2: (220, 40, 40), 3: (240, 200, 20), 4: (40, 180, 40)}
CLASS_NAMES = {1: "PZ", 2: "TZ", 3: "urethra", 4: "AFMS"}
NEEDLE_COLOR = (255, 0, 255)


def overlay_zones(img_u8, label_map, alpha=0.55):
    base = np.stack([img_u8] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    for cls, color in COLORS.items():
        m = label_map == cls
        out[m] = base[m] * (1 - alpha) + np.array(color) * alpha
    return out.astype(np.uint8)


def draw_boundary(img_rgb_arr, binary_mask, color, thickness=2):
    eroded = ndimage.binary_erosion(binary_mask, iterations=thickness)
    boundary = binary_mask & ~eroded
    out = img_rgb_arr.copy()
    out[boundary] = color
    return out


def predict_native(model, raw_f32, native_shape, device):
    norm = percentile_normalize(raw_f32)
    image_t = torch.from_numpy(norm)[None, None]
    image_t = torch.nn.functional.interpolate(image_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    image_t = image_t.repeat(1, 3, 1, 1)
    with torch.no_grad():
        logits = model.predict(image_t.to(device), rescale_to=native_shape)
        pred = logits.argmax(dim=1)[0].cpu().numpy()
    return pred


def find_needle_mask_path(case):
    prefix = case.rsplit("-", 1)[0]
    path = os.path.join(NEEDLE_ROOT, prefix, case, "needle_mask_full.png")
    return path if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/zone_seg_checkpoints_rowaxis/best.pth",
                     help="defaults to this project's current best (row-axis-retrained) checkpoint")
    ap.add_argument("--backbone-checkpoint", default=None)
    ap.add_argument("--n-cases", type=int, default=8)
    ap.add_argument("--out-dir", default="outputs/stage3_with_guo_masks")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    guo_cases = sorted(os.path.basename(d) for d in glob.glob(os.path.join(GUO_PROSTATE_ROOT, "UA-*"))
                        if os.path.exists(os.path.join(d, "mask.png")))
    cases = [c for c in guo_cases if find_needle_mask_path(c) is not None][: args.n_cases]
    print(f"{len(cases)} cases with both Guo prostate mask and needle mask: {cases}")

    default_backbone = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    model = build_model(args.backbone_checkpoint or default_backbone, unfreeze_backbone=False, device=args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded fine-tuned weights from {args.checkpoint}")

    for case in cases:
        raw = np.load(os.path.join(CAPSULE_ROOT, case, "cine_loop", "cine_loop.npy"))[0]
        prostate_mask = np.array(Image.open(os.path.join(GUO_PROSTATE_ROOT, case, "mask.png"))) > 0
        needle_mask = np.array(Image.open(find_needle_mask_path(case))) > 0

        pred_raw = predict_native(model, raw.astype(np.float32), raw.shape, args.device)
        pred_masked = np.where(prostate_mask, pred_raw, 0)

        raw_rgb = np.stack([raw] * 3, axis=-1)
        panel_unmasked = overlay_zones(raw, pred_raw)
        panel_masked = overlay_zones(raw, pred_masked)
        panel_masked = draw_boundary(panel_masked, prostate_mask, (255, 255, 255), thickness=2)
        panel_masked[needle_mask] = NEEDLE_COLOR

        n_outside = ((pred_raw > 0) & ~prostate_mask).sum()
        n_total_pred = (pred_raw > 0).sum()
        frac_outside = n_outside / max(n_total_pred, 1)

        h, w = raw.shape
        canvas = Image.new("RGB", (w * 2 + 10, h + 30), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(panel_unmasked), (0, 30))
        canvas.paste(Image.fromarray(panel_masked), (w + 10, 30))
        draw.text((5, 6), f"{case}: unmasked prediction ({frac_outside:.1%} of predicted zone px fall outside prostate)", fill=(255, 255, 0))
        draw.text((w + 15, 6), "masked to Guo's prostate mask (white) + needle (magenta)", fill=(255, 255, 0))
        out_path = os.path.join(args.out_dir, f"{case}.png")
        canvas.save(out_path)
        print(f"{case}: {frac_outside:.1%} of predicted zone pixels were outside the prostate -> saved {out_path}")


if __name__ == "__main__":
    main()
