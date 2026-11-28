"""Runs the same ProstateX-finetuned MedSAM zone model (box-atlas-prompted,
`run_zone_model.py`'s `run_volume`) on the mu-RegPro challenge dataset's own
MRI images, instead of TCIA's -- MRI only, no US side touched at all.

mu-RegPro already ships its own gland mask (mr_labels channel 0, confirmed
earlier this session: large binary mask, Smart Target clinical trial
protocol) directly on its own image grid, in NIfTI -- no TCIA-style DICOM/
SEG loading needed, no Stage 1 registration involved, this is a completely
separate MRI-only run on a different dataset's images.

Output: one zone-label NIfTI per case, saved into a NEW `mr_zone_labels/`
category folder alongside the dataset's existing `mr_images/`, `mr_labels/`,
`us_images/`, `us_labels/` -- same per-case filename (`caseXXXXXX.nii.gz`),
same spacing/origin/direction as that case's own `mr_images` file (copied
via `CopyInformation`, not re-derived) so it stays on the exact same grid.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path("/project/6106383/emese/ProstateZonesMedSam")))
from prostate_zones_medsam.data import CLASSES  # noqa: E402
from prostate_zones_medsam.model import build_medsam  # noqa: E402

sys.path.insert(0, "/project/6106383/emese/ProstateZonesMRItoUStomicroUS")
from run_zone_model import CHECKPOINT, load_atlas, run_volume  # noqa: E402

MU_REGPRO_ROOT = "/datasets/exactvu_pca/mu-regpro"

sitk.ProcessObject.SetGlobalWarningDisplay(False)


def list_cases(split):
    files = sorted(glob.glob(f"{MU_REGPRO_ROOT}/{split}/mr_images/*.nii.gz"))
    return [os.path.basename(f)[: -len(".nii.gz")] for f in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args()

    atlas, n_bins = load_atlas("outputs/box_atlas/box_atlas.npz")
    model = build_medsam().to(args.device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=args.device))
    model.eval()
    print(f"model + atlas loaded, device={args.device}")

    for split in args.splits:
        out_dir = f"{MU_REGPRO_ROOT}/{split}/mr_zone_labels"
        os.makedirs(out_dir, exist_ok=True)
        cases = list_cases(split)
        print(f"=== {split}: {len(cases)} cases ===", flush=True)

        for case_id in cases:
            out_path = f"{out_dir}/{case_id}.nii.gz"
            if os.path.exists(out_path):
                print(f"{case_id}: already done, skipping", flush=True)
                continue

            img_sitk = sitk.ReadImage(f"{MU_REGPRO_ROOT}/{split}/mr_images/{case_id}.nii.gz")
            lbl_sitk = sitk.ReadImage(f"{MU_REGPRO_ROOT}/{split}/mr_labels/{case_id}.nii.gz")
            mr_img = sitk.GetArrayFromImage(img_sitk).astype(np.float32)   # (Z,Y,X)
            mr_lbl_6ch = sitk.GetArrayFromImage(lbl_sitk)                  # (6,Z,Y,X)
            mr_mask = mr_lbl_6ch[0] > 0                                    # gland mask, (Z,Y,X)

            zone_label, zone_prob = run_volume(mr_img, mr_mask, atlas, n_bins, model, args.device)
            n_identical = sum(
                np.array_equal(zone_prob[c1] > 0.5, zone_prob[c2] > 0.5)
                for c1 in CLASSES for c2 in CLASSES if c1 < c2
            )

            out_sitk = sitk.GetImageFromArray(zone_label)
            out_sitk.CopyInformation(img_sitk)  # same spacing/origin/direction as this case's own mr_images
            sitk.WriteImage(out_sitk, out_path)

            voxel_counts = {name: int((zone_label == cid).sum()) for cid, name in CLASSES.items()}
            print(f"{case_id}: {voxel_counts}, collapsed_pairs={n_identical}/6 -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
