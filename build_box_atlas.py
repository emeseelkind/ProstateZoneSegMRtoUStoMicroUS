"""Builds a population "shape atlas" of each zone's bounding box, relative
to the whole-gland box, from the ProstateX training split.

Why this is needed: ProstateZonesMedSam's checkpoint is a box-PROMPTED
binary segmenter with zero class-conditioning -- "which zone" is carried
entirely by the box's own geometry (that's what finetuning taught it: this
box location/extent -> that zone's shape). Its own zero-shot test on
OPTIMUM already showed that giving it only a whole-gland box makes all 4
class queries collapse to identical predictions
(`../ProstateZonesMedSam/optimum_ua_zeroshot.py`) -- not a modality issue,
a missing-localization-prompt issue. TCIA has the same problem: no
per-zone ground truth to build a box from (that's what we're trying to
produce). This is "pathway B" from that project's own notes: build a
shape atlas from ProstateX's own zone volumes, register it onto a new
gland purely by geometry (its own box), and use that to synthesize
per-zone box prompts for a gland with no zone info at all.

Relative box for a class on a slice = that class's box, expressed as a
fraction of the whole-gland box's own position + extent on that slice:
    rel_x0 = (x0_class - x0_gland) / gland_width,  rel_x1 similarly, etc.
Pooled separately per RELATIVE Z-BIN (axial position within the gland's
own slice range, 0=base-most foreground slice .. 1=apex-most) since PZ/TZ
proportions genuinely change along that axis (PZ relatively larger near
apex, TZ larger mid-gland) -- pooling all slices together would wash that
out.
"""
import csv
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

NNUNET_RAW = Path(
    "/home/emese/projects/aip-medilab/emese/nnunet/nnUNet_raw/Dataset001_ProstateXZones"
)
SPLITS_CSV = Path("/datasets/exactvu_pca/ProstateX-Zone-Segmentations/splits.csv")
CLASSES = {1: "peripheral_zone", 2: "transition_zone", 3: "urethra", 4: "anterior_fibromuscular_stroma"}
MIN_MASK_AREA = 25
N_Z_BINS = 5


def _mask_to_box(mask):
    ys, xs = np.nonzero(mask)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _load_case_splits():
    rows = list(csv.DictReader(open(SPLITS_CSV)))
    out = {}
    for r in rows:
        num = "".join(c for c in r["PatientID"] if c.isdigit())
        out[f"ProstateX_{num}"] = r["split"]
    return out


def main():
    case_splits = _load_case_splits()
    lbl_dir = NNUNET_RAW / "labelsTr"

    # relative boxes, keyed by (class_id, z_bin) -> list of [rx0,ry0,rx1,ry1]
    rel_boxes = {(c, b): [] for c in CLASSES for b in range(N_Z_BINS)}
    n_cases, n_slices = 0, 0

    for lbl_path in sorted(lbl_dir.glob("*.nii.gz")):
        case_id = lbl_path.name[: -len(".nii.gz")]
        if case_splits.get(case_id) != "Train":
            continue
        label = sitk.GetArrayFromImage(sitk.ReadImage(str(lbl_path))).astype(np.uint8)  # (Z,Y,X)
        gland = label > 0
        fg_slices = np.nonzero(gland.any(axis=(1, 2)))[0]
        if len(fg_slices) < 2:
            continue
        n_cases += 1
        z_min, z_max = fg_slices.min(), fg_slices.max()
        z_span = max(z_max - z_min, 1)

        for z in fg_slices:
            gland_slice = gland[z]
            if gland_slice.sum() < MIN_MASK_AREA:
                continue
            gx0, gy0, gx1, gy1 = _mask_to_box(gland_slice)
            gw, gh = gx1 - gx0, gy1 - gy0
            if gw < 1 or gh < 1:
                continue
            z_rel = (z - z_min) / z_span
            z_bin = min(int(z_rel * N_Z_BINS), N_Z_BINS - 1)
            n_slices += 1
            for class_id in CLASSES:
                mask = label[z] == class_id
                if mask.sum() < MIN_MASK_AREA:
                    continue
                x0, y0, x1, y1 = _mask_to_box(mask)
                rel_boxes[(class_id, z_bin)].append([
                    (x0 - gx0) / gw, (y0 - gy0) / gh, (x1 - gx0) / gw, (y1 - gy0) / gh,
                ])

    print(f"pooled from {n_cases} ProstateX train cases, {n_slices} slices")
    atlas = {}
    for (class_id, z_bin), vals in rel_boxes.items():
        if not vals:
            continue
        atlas[f"{class_id}_{z_bin}"] = np.median(np.array(vals), axis=0)
        print(f"class={CLASSES[class_id]:32s} z_bin={z_bin} n={len(vals):4d} "
              f"median_rel_box={atlas[f'{class_id}_{z_bin}']}")

    os.makedirs("outputs/box_atlas", exist_ok=True)
    np.savez("outputs/box_atlas/box_atlas.npz", **atlas, n_z_bins=N_Z_BINS)
    print("saved outputs/box_atlas/box_atlas.npz")


if __name__ == "__main__":
    main()
