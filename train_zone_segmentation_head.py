"""Stage 2(c): fine-tune a DINOv3-backed segmentation head for 5-class
(background + PZ/TZ/urethra/AFMS) zone prediction on 2D microUS, using
Stage 2(a)'s propagated-label dataset (outputs/us_slices_dataset/,
3,609 slices across 30 TCIA patients).

NOT runnable from the Claude Code session that wrote this -- same GPU/
SLURM blocker as Stage 2(b) (see submit_stage2b_ssl.sh). Submit via
submit_stage2c_finetune.sh from a normal login shell.

Model: reuses DINOv3's own official segmentation decoder machinery
(dinov3.eval.segmentation.models.build_segmentation_decoder) rather than
a hand-rolled head -- same architecture Meta's own ADE20K segmentor uses,
just with num_classes=5 and (by default) our own backbone weights instead
of theirs. decoder_type="linear" (the default here) freezes the backbone
and trains only a 1x1-conv head on 4 intermediate-layer features --
deliberately the more conservative of the two established options in this
lab (see ../ProstateZonesPRIMUS and finetuning_strategy memory: frozen/
small-lr/adapters tradeoff) given this dataset is small (3,609 slices,
30 patients) and prone to overfitting with a fully unfrozen ViT-L.
--unfreeze-backbone switches to full fine-tuning at a much smaller LR if
frozen-linear underperforms -- try that second, not first.

Backbone checkpoint: defaults to the generic (not microUS-domain-adapted)
DINOv3 ViT-L checkpoint, since Stage 2(b) hasn't actually been run yet
(blocked on the same compute access). Pass --backbone-checkpoint pointing
at Stage 2(b)'s output once it exists. Known uncertainty, stated plainly:
Stage 2(b)'s checkpoint will be a full SSLMetaArch training state (student
+ teacher + optimizer), not a clean backbone-only state_dict like the one
this script's default loading path expects -- `load_state_dict(...,
strict=False)` is used defensively for this reason, but the exact key
prefix to extract (e.g. "teacher.backbone." or similar) could not be
verified without an actual Stage 2(b) checkpoint in hand to inspect.
Check `python -c "import torch; d=torch.load(ckpt); print(list(d.keys()))"`
against the real checkpoint before trusting this script's loading of it
silently "working" (a strict=False load can silently load nothing and
still not error).
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader, Dataset

DINOV3_ROOT = "/home/emese/projects/aip-medilab/emese/medprojects/proside-dino-pca/dinov3"
import sys
sys.path.insert(0, DINOV3_ROOT)

from dinov3.hub.backbones import dinov3_vitl16  # noqa: E402
from dinov3.eval.segmentation.models import build_segmentation_decoder, BackboneLayersSet  # noqa: E402

DATASET_DIR = "outputs/us_slices_dataset"
N_CLASSES = 5  # 0=background, 1=PZ, 2=TZ, 3=urethra, 4=AFMS
IMG_SIZE = 224  # matches Stage 2(b)'s SSL crop size convention
DEFAULT_BACKBONE_CKPT = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"


def percentile_normalize(img):
    """Matches ../ProstateZonesMedSam's own convention for this exact
    kind of image (percentile clip + min-max to [0,1], no ImageNet
    mean/std) -- same reasoning applies here: these are microUS images,
    not natural images, so standard ImageNet normalization stats don't
    mean anything for them."""
    lo, hi = np.percentile(img, [0.5, 99.5])
    img = np.clip(img, lo, hi)
    # np.percentile returns float64 scalars even for a float32 input --
    # `img - lo` then silently upcasts the whole array to float64 via
    # numpy's type promotion. Fed straight into a bf16-aware conv layer,
    # that produced `RuntimeError: Input type (double) and bias type
    # (c10::BFloat16) should be the same` on the real training run
    # (job 7861861) -- the smoke test used torch.randn() synthetic
    # tensors (float32 by construction) and never exercised this
    # function, so it missed this entirely. Force back to float32.
    return ((img - lo) / max(hi - lo, 1e-6)).astype(np.float32)


class ZoneSliceDataset(Dataset):
    def __init__(self, patients, manifest_rows, dataset_dir=DATASET_DIR):
        self.rows = [r for r in manifest_rows if r["patient"] in patients]
        self.dataset_dir = dataset_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        d = np.load(os.path.join(self.dataset_dir, row["file"]))
        image = percentile_normalize(d["image"].astype(np.float32))
        label = d["label"].astype(np.int64)

        image_t = torch.from_numpy(image)[None, None]  # (1,1,H,W)
        image_t = F.interpolate(image_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        image_t = image_t.repeat(1, 3, 1, 1)[0]  # (3,H,W)

        label_t = torch.from_numpy(label)[None, None].float()
        label_t = F.interpolate(label_t, size=(IMG_SIZE, IMG_SIZE), mode="nearest")[0, 0].long()

        return image_t, label_t


def patient_split(manifest_rows, val_frac=0.2, seed=0):
    patients = sorted(set(r["patient"] for r in manifest_rows))
    rng = random.Random(seed)
    rng.shuffle(patients)
    n_val = max(1, int(len(patients) * val_frac))
    return set(patients[n_val:]), set(patients[:n_val])


def kfold_patient_split(manifest_rows, fold, n_folds=5, seed=0):
    """Same shuffle ordering across all folds (fixed seed) so every patient
    lands in exactly one fold's validation set across the full k-fold run --
    contiguous chunks of the shuffled list, not a fresh random draw per fold
    (a fresh draw per fold could leave some patients never validated on and
    others validated on repeatedly)."""
    patients = sorted(set(r["patient"] for r in manifest_rows))
    rng = random.Random(seed)
    rng.shuffle(patients)
    n = len(patients)
    # even-as-possible chunk sizes so a non-divisible patient count (e.g. 30/5=6
    # exactly, but this isn't assumed) doesn't silently drop or duplicate patients
    base, extra = divmod(n, n_folds)
    sizes = [base + 1 if i < extra else base for i in range(n_folds)]
    starts = [sum(sizes[:i]) for i in range(n_folds)]
    val_patients = set(patients[starts[fold]: starts[fold] + sizes[fold]])
    train_patients = set(patients) - val_patients
    return train_patients, val_patients


def soft_dice_loss(logits, target, n_classes, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    target_onehot = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * target_onehot).sum(dims)
    union = probs.sum(dims) + target_onehot.sum(dims)
    dice_per_class = (2 * intersection + eps) / (union + eps)
    return 1 - dice_per_class.mean()


def build_model(backbone_checkpoint, unfreeze_backbone, device):
    backbone = dinov3_vitl16(pretrained=False)
    state = torch.load(backbone_checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    msg = backbone.load_state_dict(state, strict=False)
    print(f"backbone checkpoint load message: {msg}")

    model = build_segmentation_decoder(
        backbone_model=backbone,
        backbone_out_layers=BackboneLayersSet.FOUR_EVEN_INTERVALS,
        decoder_type="linear",
        num_classes=N_CLASSES,
        autocast_dtype=torch.bfloat16,
    )
    if unfreeze_backbone:
        # FeatureDecoder's backbone submodule is wrapped in
        # ModelWithIntermediateLayers for decoder_type="linear" -- unwrap
        # to flip requires_grad back on if explicitly requested.
        model.segmentation_model[0].requires_grad_(True)
    model.to(device)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=DATASET_DIR)
    ap.add_argument("--backbone-checkpoint", default=DEFAULT_BACKBONE_CKPT)
    ap.add_argument("--unfreeze-backbone", action="store_true",
                     help="full fine-tune instead of frozen-linear-probe (try second, not first)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3,
                     help="head LR (linear-probe default). If --unfreeze-backbone, "
                          "also sets --backbone-lr, default much lower, see below.")
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--val-frac", type=float, default=0.2,
                     help="ignored when --n-folds > 1")
    ap.add_argument("--n-folds", type=int, default=1,
                     help="1 = original single fixed 80/20 split (patient_split). "
                          ">1 = k-fold cross-validation: --fold selects which chunk "
                          "of the shuffled patient list is held out as validation "
                          "(kfold_patient_split). Run once per fold (separate jobs), "
                          "each with its own --checkpoint-dir.")
    ap.add_argument("--fold", type=int, default=0,
                     help="which fold to run as validation, 0-indexed; only used when --n-folds > 1")
    ap.add_argument("--checkpoint-dir", default="outputs/zone_seg_checkpoints")
    ap.add_argument("--wandb-project", default="prostatezones-zone-segmentation")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    with open(os.path.join(args.dataset_dir, "manifest.csv")) as f:
        manifest_rows = list(csv.DictReader(f))
    if args.n_folds > 1:
        train_patients, val_patients = kfold_patient_split(manifest_rows, args.fold, args.n_folds)
        print(f"fold {args.fold}/{args.n_folds}: {len(train_patients)} train patients, {len(val_patients)} val patients")
    else:
        train_patients, val_patients = patient_split(manifest_rows, args.val_frac)
        print(f"{len(train_patients)} train patients, {len(val_patients)} val patients")

    train_ds = ZoneSliceDataset(train_patients, manifest_rows, dataset_dir=args.dataset_dir)
    val_ds = ZoneSliceDataset(val_patients, manifest_rows, dataset_dir=args.dataset_dir)
    print(f"{len(train_ds)} train slices, {len(val_ds)} val slices")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = build_model(args.backbone_checkpoint, args.unfreeze_backbone, args.device)

    param_groups = [{"params": model.segmentation_model[1].parameters(), "lr": args.lr}]
    if args.unfreeze_backbone:
        param_groups.append({"params": model.segmentation_model[0].parameters(), "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    wandb.init(project=args.wandb_project, config=vars(args))

    best_val_dice = 0.0
    best_val_dice_per_class = [0.0] * N_CLASSES
    for epoch in range(args.epochs):
        model.train()
        if not args.unfreeze_backbone:
            model.segmentation_model[0].eval()  # keep frozen backbone's BN/dropout (if any) in eval mode
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(args.device), labels.to(args.device)
            logits = model.forward(images)
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, labels) + soft_dice_loss(logits, labels, N_CLASSES)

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
    import json
    with open(os.path.join(args.checkpoint_dir, "fold_result.json"), "w") as f:
        json.dump({
            "fold": args.fold, "n_folds": args.n_folds,
            "n_train_patients": len(train_patients), "n_val_patients": len(val_patients),
            "val_patients": sorted(val_patients),
            "best_mean_val_dice": best_val_dice,
            "best_val_dice_per_class": best_val_dice_per_class,
        }, f, indent=2)


if __name__ == "__main__":
    main()
