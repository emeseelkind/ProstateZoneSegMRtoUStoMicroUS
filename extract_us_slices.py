"""Stage 2(a), step 2: extract 2D (image, zone-label) slice pairs from
every patient's warped US-space zone volume (`warp_zone_labels_to_us.py`)
-- the actual "synthetic 2D zone-labeled TRUS" training set the plan
calls for, to later fine-tune a microUS-pretrained encoder on
(Stage 2(b)/(c), not done here).

Each kept slice is one 2D cross-section of real conventional-TRUS B-mode
image data, paired with its propagated 4-class (+background) zone label.
Slices with too little zone coverage are dropped (mostly near the apex/
base edges, where Stage 1's own validation already found the propagated
labels are least reliable -- consistent with that, not a new assumption).

`--axis`: the volume is `(frame, row, col)`, isotropic voxels (confirmed
0.178mm/voxel via `tcia_loader.load_us_volume`, patient 0001). Slicing
along the native `frame` axis (the default, and the only axis used
before this flag existed) always gives a SQUARE 360x360 cross-section
(64.08mm x 64.08mm) -- an artifact of how Artemis's 200-degree rotational
reconstruction grid happens to be built, not a real anatomical square
FOV. Slicing along `row` or `col` instead gives a RECTANGULAR 227x360
cross-section (40.4mm x 64.1mm, aspect 1.586) -- much closer to
OPTIMUM/ExactVu's real linear-probe FOV (46.08mm x 28mm, aspect 1.646,
from UA_annotated_capsule_v0's acquisition_metadata.json) than the
native axis's square crop. `row` and `col` are geometrically equivalent
for this dataset (same aspect ratio by construction -- rows and cols are
both 360) so `row` is the default when non-native.
"""
import argparse
import os

import numpy as np

import tcia_loader as tl

MIN_LABELED_FRACTION = 0.05  # of the US frame's own foreground pixels


def extract_patient_slices(patient_id, axis="frame"):
    zone_data = np.load(f"outputs/zone_label_us/{patient_id}_zone_label_us.npz")
    zone_label_us = zone_data["zone_label_us"]

    df = tl.load_biopsy_points(patient_id)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    us_arr, us_affine, _ = tl.load_us_volume(patient_id, us_series)

    axis_idx = {"frame": 0, "row": 1, "col": 2}[axis]
    n_slices = us_arr.shape[axis_idx]

    images, labels, zs = [], [], []
    for z in range(n_slices):
        label_slice = np.take(zone_label_us, z, axis=axis_idx)
        n_labeled = (label_slice > 0).sum()
        if n_labeled < MIN_LABELED_FRACTION * label_slice.size:
            continue
        images.append(np.take(us_arr, z, axis=axis_idx).astype(np.uint8))
        labels.append(label_slice)
        zs.append(z)

    return images, labels, zs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/us_slices_dataset")
    ap.add_argument("--axis", choices=["frame", "row", "col"], default="frame",
                     help="which volume axis to slice along -- see module docstring")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = []
    zone_label_files = sorted(f for f in os.listdir("outputs/zone_label_us") if f.endswith("_zone_label_us.npz"))
    patients = [f[: -len("_zone_label_us.npz")] for f in zone_label_files]

    for pid in patients:
        images, labels, zs = extract_patient_slices(pid, axis=args.axis)
        for img, lbl, z in zip(images, labels, zs):
            fname = f"{pid}_{args.axis}{z:04d}"
            np.savez(os.path.join(args.out_dir, f"{fname}.npz"), image=img, label=lbl)
            manifest.append({"patient": pid, "z": z, "file": f"{fname}.npz"})
        print(f"{pid}: {len(images)} slices kept", flush=True)

    import pandas as pd
    pd.DataFrame(manifest).to_csv(os.path.join(args.out_dir, "manifest.csv"), index=False)
    print(f"\nTotal: {len(manifest)} slices across {len(patients)} patients -> {args.out_dir}")


if __name__ == "__main__":
    main()
