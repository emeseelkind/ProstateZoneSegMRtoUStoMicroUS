"""Builds the JSON/YAML inputs `unigradicon-finetune` needs (see
https://github.com/uncbiag/uniGradICON `src/unigradicon/finetuning/README.md`),
from `rigid_init.py`'s per-case outputs (rigidly pre-aligned MR image + gland
mask, already resampled onto that case's own US grid).

Only new piece of data prep here: `us_labels` ships as a 4D (6,Z,Y,X) NIfTI
(channel 0 = gland mask); unigradicon's Dice loss needs a plain same-grid
3D segmentation file, so channel 0 is extracted to its own file per case.
The MR side's segmentation is `rigid_init.py`'s already-produced
`mr_prerigid_masks/<case>.nii.gz` -- no new extraction needed there.

Output:
  outputs/unigradicon_data/<split>/us_gland_masks/<case>.nii.gz
  unigradicon_muregpro/configs/train_pairs.json, val_pairs.json
  unigradicon_muregpro/configs/finetune.yaml (paper's best config: pretrained
  multigradicon, LNCC^2, lambda=1.5, dice_loss_weight=1, batch 1, lr 5e-5 --
  Table 1/2's headline prostate result -- task-specific only, since this
  project has no kidney/TRUSTED dataset to reproduce the paper's "joint
  multimodal" setting)
"""
import argparse
import json
import os
import sys

import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import muregpro_loader as ml  # noqa: E402 (also sets single-threaded ITK, avoiding this node's sitk.Resample segfault)

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(PROJECT_ROOT, "outputs", "unigradicon_data")
CONFIG_DIR = os.path.join(HERE, "configs")


def extract_us_gland_mask(case_id, split):
    out_dir = os.path.join(DATA_DIR, split, "us_gland_masks")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{case_id}.nii.gz")
    if not os.path.exists(out_path):
        us_img = sitk.ReadImage(f"{ml.ROOT}/{split}/us_images/{case_id}.nii.gz")
        lbl_img = sitk.ReadImage(f"{ml.ROOT}/{split}/us_labels/{case_id}.nii.gz")
        lbl_arr = sitk.GetArrayFromImage(lbl_img)
        gland = sitk.GetImageFromArray((lbl_arr[0] > 0).astype("uint8"))
        gland.CopyInformation(us_img)
        sitk.WriteImage(gland, out_path)
    return out_path


def build_pairs_json(split):
    cases = ml.list_cases(split)
    data = []
    n_ok = 0
    for case_id in cases:
        mr_img = os.path.join(DATA_DIR, split, "mr_prerigid_images", f"{case_id}.nii.gz")
        mr_seg = os.path.join(DATA_DIR, split, "mr_prerigid_masks", f"{case_id}.nii.gz")
        if not (os.path.exists(mr_img) and os.path.exists(mr_seg)):
            print(f"  [skip] {case_id}: rigid_init.py output missing, run that first", flush=True)
            continue
        us_img = f"{ml.ROOT}/{split}/us_images/{case_id}.nii.gz"
        us_seg = extract_us_gland_mask(case_id, split)
        data.append({"image": mr_img, "segmentation": mr_seg, "modality": "mri", "subject_id": case_id})
        data.append({"image": us_img, "segmentation": us_seg, "modality": "us", "subject_id": case_id})
        n_ok += 1

    os.makedirs(CONFIG_DIR, exist_ok=True)
    out_path = os.path.join(CONFIG_DIR, f"{split}_pairs.json")
    with open(out_path, "w") as f:
        json.dump({"data": data}, f, indent=2)
    print(f"{split}: {n_ok}/{len(cases)} cases paired -> {out_path} ({len(data)} image entries)")
    return n_ok


FINETUNE_YAML = """\
# US-multiGradICON reproduction (d'Albenzio/Gabi et al.,
# papers/Global_to_Local_Registration_Gabi.pdf), task-specific prostate
# finetuning only (no kidney/TRUSTED data available in this project for
# their "joint multimodal" setting). Hyperparameters match the paper's
# best reported config (Table 1/2): pretrained multiGradICON init, LNCC^2
# similarity, lambda=1.5 inverse-consistency weight, Dice supervision
# weight 1, batch size 1, lr 5e-5, 300 epochs, input 175^3.
experiment:
  name: "{name}"
  model_weights: "multigradicon"

training:
  batch_size: 1
  gpus: [0]
  epochs: {epochs}
  eval_period: 10
  save_period: 50
  learning_rate: 5.0e-5
  input_shape: [175, 175, 175]
  seed: 42

  lambda: 1.5
  similarity: "lncc2"
  dice_loss_weight: 1.0

datasets:
  - name: "muregpro_prostate"
    type: "paired"
    json_file: "train_pairs.json"
    is_ct: false
    quantile_range: [0.0, 0.99]
"""


def write_yaml(name, epochs):
    out_path = os.path.join(CONFIG_DIR, f"{name}.yaml")
    with open(out_path, "w") as f:
        f.write(FINETUNE_YAML.format(name=name, epochs=epochs))
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-epochs", type=int, default=2)
    ap.add_argument("--full-epochs", type=int, default=300)
    args = ap.parse_args()

    for split in ("train", "val"):
        build_pairs_json(split)
    write_yaml("smoke_finetune", args.smoke_epochs)
    write_yaml("full_finetune", args.full_epochs)


if __name__ == "__main__":
    main()
