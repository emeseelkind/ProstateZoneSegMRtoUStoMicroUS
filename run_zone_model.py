"""Runs ProstateZonesMedSam's checkpoint on a TCIA patient's own MR volume,
using the box atlas (`build_box_atlas.py`) to synthesize a per-zone box
prompt per slice instead of the whole-gland box that collapsed all 4
classes to identical masks in that project's own OPTIMUM zero-shot test.

Output: a per-patient MRI-space zone label volume (uint8, 0=background,
1..4=CLASSES), same shape/affine as `tcia_loader.load_mr_mask`, ready to
warp through the Stage-1 affine into US space.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("/project/6106383/emese/ProstateZonesMedSam")))
from prostate_zones_medsam.data import CLASSES  # noqa: E402
from prostate_zones_medsam.model import build_medsam  # noqa: E402

import tcia_loader as tl

CHECKPOINT = "/project/6106383/emese/ProstateZonesMedSam/checkpoints_frozen/best.pth"
# The model was finetuned at PROMPT_IMAGE_SIZE=1024 (data.py), but a
# single image_encoder forward pass at 1024x1024 got killed consistently
# on this login node (confirmed via an isolated all-zeros-tensor test --
# not a data/memory-leak issue: swap was 100% full, ~4GB truly free of
# 94GB, at the time). SAM's image encoder handles other input sizes
# without erroring (its attention is relative-position-based), but its
# PromptEncoder's dense embedding grid is fixed at construction
# (image_embedding_size=(64,64), i.e. 1024/patch_size16) regardless of
# what the encoder actually ran at -- feeding it a smaller input makes
# the encoder's own output grid smaller too (512 -> 32x32), which the
# mask_decoder then rejects (shape mismatch against the fixed 64x64
# dense prompt embedding). Fix: run the (expensive, resolution-scaling)
# encoder at ENCODER_IMAGE_SIZE=512, then bilinearly upsample its output
# feature map back to the 64x64 grid PromptEncoder/MaskDecoder expect --
# cheap, and valid (just a smoother version of what a native-1024 forward
# pass's feature map would have been), unlike shrinking the whole model.
# Box coordinates are still scaled against the ORIGINAL 1024 reference
# frame, since that's what PromptEncoder's own coordinate normalization
# assumes (input_image_size=(1024,1024), fixed at construction).
PROMPT_IMAGE_SIZE = 1024
ENCODER_IMAGE_SIZE = 512
EMBED_GRID_SIZE = PROMPT_IMAGE_SIZE // 16


def _mask_to_box(mask):
    ys, xs = np.nonzero(mask)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def normalize_image(img_slice):
    lo, hi = np.percentile(img_slice, [0.5, 99.5])
    img_slice = np.clip(img_slice, lo, hi)
    return (img_slice - lo) / max(hi - lo, 1e-6)


def load_atlas(path="outputs/box_atlas/box_atlas.npz"):
    data = np.load(path)
    n_bins = int(data["n_z_bins"])
    atlas = {}
    for class_id in CLASSES:
        for b in range(n_bins):
            key = f"{class_id}_{b}"
            if key in data:
                atlas[(class_id, b)] = data[key]
    return atlas, n_bins


def class_box_from_atlas(atlas, n_bins, class_id, z_bin, gland_box):
    gx0, gy0, gx1, gy1 = gland_box
    gw, gh = gx1 - gx0, gy1 - gy0
    rel = atlas.get((class_id, z_bin))
    if rel is None:
        return gland_box
    rx0, ry0, rx1, ry1 = rel
    return (gx0 + rx0 * gw, gy0 + ry0 * gh, gx0 + rx1 * gw, gy0 + ry1 * gh)


@torch.no_grad()
def run_volume(mr_img, mr_mask, atlas, n_bins, model, device="cpu"):
    """Core box-atlas-prompted MedSAM inference, given an MR image volume and
    its gland mask directly (both (Z,H,W), same grid) -- split out from
    `run_patient` so other datasets (not just TCIA, via `tl.load_mr_mask`/
    `tl.load_mr_volume`) can reuse the exact same model logic. Pure
    extraction, no behavior change from the original single-function version.
    """
    zs = np.nonzero(mr_mask.any(axis=(1, 2)))[0]
    z_min, z_max = zs.min(), zs.max()
    z_span = max(z_max - z_min, 1)

    zone_prob = np.zeros((len(CLASSES) + 1, *mr_mask.shape), dtype=np.float32)
    for z in zs:
        gland_slice = mr_mask[z]
        if gland_slice.sum() < 25:
            continue
        gland_box = _mask_to_box(gland_slice)
        z_bin = min(int(((z - z_min) / z_span) * n_bins), n_bins - 1)

        img_slice = mr_img[z]
        h, w = img_slice.shape
        img_t = torch.from_numpy(normalize_image(img_slice).astype(np.float32))[None, None]
        img_enc_in = F.interpolate(img_t, size=(ENCODER_IMAGE_SIZE, ENCODER_IMAGE_SIZE), mode="bilinear",
                                    align_corners=False).repeat(1, 3, 1, 1).to(device)
        image_embedding = model.image_encoder(img_enc_in)
        image_embedding = F.interpolate(image_embedding, size=(EMBED_GRID_SIZE, EMBED_GRID_SIZE),
                                         mode="bilinear", align_corners=False)
        sx, sy = PROMPT_IMAGE_SIZE / w, PROMPT_IMAGE_SIZE / h

        for class_id in CLASSES:
            box = class_box_from_atlas(atlas, n_bins, class_id, z_bin, gland_box)
            box_1024 = torch.tensor(
                [[box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]],
                dtype=torch.float32, device=device,
            )
            sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=box_1024[:, None, :], masks=None)
            low_res_logits, _ = model.mask_decoder(
                image_embeddings=image_embedding, image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb, dense_prompt_embeddings=dense_emb,
                multimask_output=False,
            )
            prob = torch.sigmoid(low_res_logits[0, 0])
            prob_full = F.interpolate(prob[None, None], size=(h, w), mode="bilinear",
                                       align_corners=False)[0, 0].cpu().numpy()
            zone_prob[class_id, z] = prob_full * gland_slice

    zone_prob[0] = 1 - zone_prob[1:].max(axis=0)  # background "probability"
    zone_label = zone_prob.argmax(axis=0).astype(np.uint8)
    zone_label[~mr_mask] = 0
    return zone_label, zone_prob


@torch.no_grad()
def run_patient(patient_id, mr_series, device="cpu", threshold=0.5):
    atlas, n_bins = load_atlas()
    model = build_medsam().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    mr_mask, mr_affine = tl.load_mr_mask(patient_id, mr_series, "Prostate")
    mr_img, img_affine = tl.load_mr_volume(patient_id, mr_series)
    assert np.allclose(mr_affine, img_affine, atol=1e-3)

    zone_label, zone_prob = run_volume(mr_img, mr_mask, atlas, n_bins, model, device)
    return zone_label, mr_affine, zone_prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patient")
    ap.add_argument("--mr-series", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default="outputs/zone_label_mri")
    args = ap.parse_args()

    zone_label, affine, zone_prob = run_patient(args.patient, args.mr_series, device=args.device)
    for class_id, name in CLASSES.items():
        print(f"{name:32s} n_voxels={int((zone_label == class_id).sum())}")
    n_identical = sum(
        np.array_equal(zone_prob[c1] > 0.5, zone_prob[c2] > 0.5)
        for c1 in CLASSES for c2 in CLASSES if c1 < c2
    )
    print(f"pairs of classes with IDENTICAL predicted masks: {n_identical} / 6")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.patient}_zone_label.npz")
    np.savez(out_path, zone_label=zone_label, affine=affine)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
