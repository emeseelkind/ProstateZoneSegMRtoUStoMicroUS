"""Stage 2(c) variant: FreqDINO-style frequency/boundary-aware decoder
(freqdino_model.py, ported from arXiv:2512.11335's real public code,
github.com/MingLang-FD/FreqDINO) on top of this project's own frozen
DINOv3 backbone, in place of train_zone_segmentation_head.py's plain
1x1-conv linear decoder.

Backbone loading is copied verbatim from train_zone_segmentation_head.py's
build_model() (same checkpoint, same full-freeze, same import path) --
deliberately NOT the reference FreqDINO code's own per-block Adapter
wrapper (see freqdino_model.py's docstring for why, and why that's a
real handicap relative to the paper's own setup, not a neutral port).

Mask loss: this project's own cross_entropy + soft_dice_loss, unchanged.
Boundary loss: BCEWithLogits against a boundary mask generated here from
the propagated multi-class label (any-4-neighbor-differs rule) -- the
reference paper's own boundary-generation method ("morphological
operations" on its binary masks) doesn't transfer directly to a 5-class
label, so this is a reimplementation of that idea for our label format,
not a port of their exact code. Combined as paper's own weighting,
lambda_b=0.3: total = mask_loss + 0.3 * boundary_loss.

Same dataset/split/training conventions as train_zone_segmentation_head.py
(ZoneSliceDataset, patient_split, 50 epochs, batch 16, AdamW) for direct
comparability -- only the model and the added boundary loss term differ.
"""
import argparse
import csv
import json
import os

import torch
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader

from train_zone_segmentation_head import (
    DATASET_DIR, DEFAULT_BACKBONE_CKPT, DINOV3_ROOT, IMG_SIZE, N_CLASSES,
    ZoneSliceDataset, patient_split, soft_dice_loss,
)

import sys
sys.path.insert(0, DINOV3_ROOT)
from dinov3.hub.backbones import dinov3_vitl16  # noqa: E402

from freqdino_model import FreqDINOModel  # noqa: E402


def make_boundary_target(labels):
    """labels: LongTensor [B,H,W]. Returns FloatTensor [B,1,H,W] in
    {0,1}: 1 wherever a pixel's class differs from any of its 4 immediate
    neighbors (edge-replicated at the border, not wrapped)."""
    x = labels.float()[:, None]  # [B,1,H,W]
    pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    up = pad[:, :, :-2, 1:-1]
    down = pad[:, :, 2:, 1:-1]
    left = pad[:, :, 1:-1, :-2]
    right = pad[:, :, 1:-1, 2:]
    boundary = (x != up) | (x != down) | (x != left) | (x != right)
    return boundary.float()


def build_backbone(backbone_checkpoint, device):
    """Verbatim copy of build_model()'s backbone-loading lines
    (train_zone_segmentation_head.py) -- same checkpoint, same full
    freeze, no build_segmentation_decoder wrapping (FreqDINOModel reads
    x_norm_patchtokens directly instead)."""
    backbone = dinov3_vitl16(pretrained=False)
    state = torch.load(backbone_checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    msg = backbone.load_state_dict(state, strict=False)
    print(f"backbone checkpoint load message: {msg}")
    backbone.requires_grad_(False)
    backbone.to(device)
    backbone.eval()
    return backbone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=DATASET_DIR)
    ap.add_argument("--backbone-checkpoint", default=DEFAULT_BACKBONE_CKPT)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3,
                     help="LR for the new FreqDINO modules + decoder (backbone stays frozen, see docstring)")
    ap.add_argument("--boundary-weight", type=float, default=0.3, help="lambda_b, matches the paper's own value")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--checkpoint-dir", default="outputs/zone_seg_checkpoints_freqdino")
    ap.add_argument("--wandb-project", default="prostatezones-zone-segmentation-freqdino")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    with open(os.path.join(args.dataset_dir, "manifest.csv")) as f:
        manifest_rows = list(csv.DictReader(f))
    train_patients, val_patients = patient_split(manifest_rows, args.val_frac)
    print(f"{len(train_patients)} train patients, {len(val_patients)} val patients")

    train_ds = ZoneSliceDataset(train_patients, manifest_rows, dataset_dir=args.dataset_dir)
    val_ds = ZoneSliceDataset(val_patients, manifest_rows, dataset_dir=args.dataset_dir)
    print(f"{len(train_ds)} train slices, {len(val_ds)} val slices")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    backbone = build_backbone(args.backbone_checkpoint, args.device)
    model = FreqDINOModel(backbone, img_size=IMG_SIZE, feat_dim=1024, n_classes=N_CLASSES).to(args.device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_trainable/1e6:.2f}M / {n_total/1e6:.2f}M total")

    trainable_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    wandb.init(project=args.wandb_project, config=vars(args))

    best_val_dice = 0.0
    best_val_dice_per_class = [0.0] * N_CLASSES
    for epoch in range(args.epochs):
        model.train()
        model.backbone.eval()  # stays frozen/eval regardless of model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(args.device), labels.to(args.device)
            mask_logits, boundary_logits = model(images)
            mask_logits = F.interpolate(mask_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            boundary_logits = F.interpolate(boundary_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)

            mask_loss = F.cross_entropy(mask_logits, labels) + soft_dice_loss(mask_logits, labels, N_CLASSES)
            boundary_target = make_boundary_target(labels)
            boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundary_target)
            loss = mask_loss + args.boundary_weight * boundary_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_dice_per_class = torch.zeros(N_CLASSES)
        n_val_batches = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(args.device), labels.to(args.device)
                logits = model.predict(images, rescale_to=labels.shape[-2:])
                preds = logits.argmax(dim=1)
                for c in range(N_CLASSES):
                    pred_c, label_c = (preds == c), (labels == c)
                    inter = (pred_c & label_c).sum().float()
                    union = pred_c.sum().float() + label_c.sum().float()
                    val_dice_per_class[c] += (2 * inter / union.clamp(min=1)).cpu()
                n_val_batches += 1
        val_dice_per_class /= max(n_val_batches, 1)
        mean_val_dice = val_dice_per_class.mean().item()

        print(f"epoch {epoch}: train_loss={train_loss:.4f} mean_val_dice={mean_val_dice:.4f} "
              f"per_class={val_dice_per_class.tolist()}")
        wandb.log({
            "epoch": epoch, "train_loss": train_loss, "val/mean_dice": mean_val_dice,
            "val/dice_background": val_dice_per_class[0].item(),
            "val/dice_pz": val_dice_per_class[1].item(),
            "val/dice_tz": val_dice_per_class[2].item(),
            "val/dice_urethra": val_dice_per_class[3].item(),
            "val/dice_afms": val_dice_per_class[4].item(),
        })

        if mean_val_dice > best_val_dice:
            best_val_dice = mean_val_dice
            best_val_dice_per_class = val_dice_per_class.tolist()
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "best.pth"))
        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "last.pth"))

    print(f"done. best mean val Dice: {best_val_dice:.4f}")
    with open(os.path.join(args.checkpoint_dir, "fold_result.json"), "w") as f:
        json.dump({
            "n_train_patients": len(train_patients), "n_val_patients": len(val_patients),
            "val_patients": sorted(val_patients),
            "best_mean_val_dice": best_val_dice,
            "best_val_dice_per_class": best_val_dice_per_class,
        }, f, indent=2)


if __name__ == "__main__":
    main()
