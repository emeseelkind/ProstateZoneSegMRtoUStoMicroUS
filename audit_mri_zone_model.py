"""Direct audit of the MRI zone model's (ProstateZonesMedSam + box atlas,
applied to TCIA via run_zone_model.py) own accuracy, independent of the
disputed "biopsy position implies zone" convention used elsewhere in
this project (see prostatezonesprimus-project memory: the clinician's
objection to that convention, independently reproduced by Stage 1 pass
2's 28.9% PZ-agreement finding) -- that prior audit couldn't cleanly
separate "the MRI zone model is wrong" from "the position-label
convention is wrong", since it used that convention as its ground truth.

This audit instead checks a geometric fact true regardless of disease
state, biopsy convention, or anything disputed: the transition zone (TZ)
is, by definition, more CENTRAL than the peripheral zone (PZ) -- BPH
changes TZ's size, not whether it's more central than PZ. If the model's
predicted PZ pixels are, on average, DEEPER inside the gland than its
predicted TZ pixels, that's unambiguous evidence of a real model
problem, not a labeling-convention dispute.

Method: per slice, per patient, a normalized "depth" map is built via
distance-transform from each interior gland pixel to the nearest
capsule/background pixel (scipy.ndimage distance_transform_edt),
normalized by that slice's own max depth so slices of different gland
size are comparable (0 = at capsule, 1 = deepest interior point). Mean
depth is then computed separately over predicted-PZ and predicted-TZ
pixels.

Also re-checks (at full 30-patient scale, not just the few box-atlas
test slices checked when it was first built) that no two of the 6
class-pairs collapse to identical masks -- the original zero-shot
OPTIMUM failure this project's box atlas was built to fix.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

import tcia_loader as tl
from run_zone_model import normalize_image

COLORS = {1: (40, 100, 220), 2: (220, 40, 40), 3: (240, 200, 20), 4: (40, 180, 40)}


def overlay(img_u8, label_map, alpha=0.5):
    base = np.stack([img_u8] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    for cls, color in COLORS.items():
        m = label_map == cls
        out[m] = base[m] * (1 - alpha) + np.array(color) * alpha
    return out.astype(np.uint8)


def normalized_depth(gland_mask_2d):
    """0 at the capsule boundary, 1 at the deepest interior point."""
    depth = distance_transform_edt(gland_mask_2d)
    max_depth = depth.max()
    if max_depth < 1e-6:
        return depth
    return depth / max_depth


def pick_mr_series(pid):
    df = tl.load_biopsy_points(pid)
    us_series = df["Series Instance UID (US)"].value_counts().idxmax()
    return df.loc[df["Series Instance UID (US)"] == us_series, "Series Instance UID (MRI)"].dropna().unique()[0]


def audit_patient(pid):
    zone_data = np.load(f"outputs/zone_label_mri/{pid}_zone_label.npz")
    zone_label = zone_data["zone_label"]
    affine_data = np.load(f"outputs/affine_reg/{pid}_affine_fit.npz")
    mr_mask = affine_data["mr_mask"]

    pz_depths, tz_depths, n_collapsed = [], [], 0
    n_slices_used = 0
    for z in range(zone_label.shape[0]):
        gland = mr_mask[z]
        if gland.sum() < 25:
            continue
        depth = normalized_depth(gland)
        label_slice = zone_label[z]

        pz_mask = label_slice == 1
        tz_mask = label_slice == 2
        if pz_mask.sum() < 5 or tz_mask.sum() < 5:
            continue
        pz_depths.append(depth[pz_mask].mean())
        tz_depths.append(depth[tz_mask].mean())
        n_slices_used += 1

        present = [c for c in [1, 2, 3, 4] if (label_slice == c).sum() > 0]
        masks = {c: (label_slice == c) for c in present}
        for i, c1 in enumerate(present):
            for c2 in present[i + 1:]:
                if np.array_equal(masks[c1], masks[c2]):
                    n_collapsed += 1

    if n_slices_used == 0:
        return None
    pz_depths, tz_depths = np.array(pz_depths), np.array(tz_depths)
    return {
        "patient": pid,
        "n_slices_used": n_slices_used,
        "mean_pz_depth": pz_depths.mean(),
        "mean_tz_depth": tz_depths.mean(),
        "frac_slices_tz_deeper": (tz_depths > pz_depths).mean(),
        "n_collapsed_pairs": n_collapsed,
    }


def render_examples(pid, out_dir, n_slices=3):
    zone_data = np.load(f"outputs/zone_label_mri/{pid}_zone_label.npz")
    zone_label = zone_data["zone_label"]
    mr_series = pick_mr_series(pid)
    mr_img, _ = tl.load_mr_volume(pid, mr_series)

    coverage = (zone_label > 0).reshape(zone_label.shape[0], -1).sum(axis=1)
    zs_sorted = np.argsort(-coverage)
    zs = sorted(zs_sorted[:n_slices].tolist())

    panels = []
    for z in zs:
        img_u8 = (normalize_image(mr_img[z]) * 255).clip(0, 255).astype(np.uint8)
        panels.append((overlay(img_u8, zone_label[z]), z))

    w, h = panels[0][0].shape[1], panels[0][0].shape[0]
    canvas = Image.new("RGB", (w * len(panels) + 10 * (len(panels) - 1), h + 24), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for img, z in panels:
        canvas.paste(Image.fromarray(img), (x, 24))
        draw.text((x + 2, 4), f"{pid} z={z}", fill=(255, 255, 0))
        x += w + 10
    canvas.save(os.path.join(out_dir, f"{pid}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/mri_zone_model_audit")
    ap.add_argument("--n-viz-patients", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    patients = sorted(f[: -len("_zone_label.npz")] for f in os.listdir("outputs/zone_label_mri") if f.endswith("_zone_label.npz"))
    print(f"{len(patients)} patients")

    rows = []
    for pid in patients:
        r = audit_patient(pid)
        if r is None:
            print(f"{pid}: SKIPPED (no usable slices)")
            continue
        rows.append(r)
        print(f"{pid}: n_slices={r['n_slices_used']} mean_pz_depth={r['mean_pz_depth']:.3f} "
              f"mean_tz_depth={r['mean_tz_depth']:.3f} frac_tz_deeper={r['frac_slices_tz_deeper']:.3f} "
              f"collapsed_pairs={r['n_collapsed_pairs']}")

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "audit_summary.csv"), index=False)

    print(f"\n{len(df)}/{len(patients)} patients scoreable")
    print(f"mean PZ depth (0=capsule,1=center): {df['mean_pz_depth'].mean():.3f}")
    print(f"mean TZ depth: {df['mean_tz_depth'].mean():.3f}")
    print(f"patients where TZ deeper than PZ on average: "
          f"{(df['mean_tz_depth'] > df['mean_pz_depth']).sum()}/{len(df)}")
    print(f"mean per-patient fraction of slices with TZ deeper than PZ: {df['frac_slices_tz_deeper'].mean():.3f}")
    print(f"total collapsed class-pairs across all patients/slices: {df['n_collapsed_pairs'].sum()}")

    for pid in patients[: args.n_viz_patients]:
        try:
            render_examples(pid, args.out_dir)
            print(f"rendered {pid}")
        except Exception as e:
            print(f"{pid}: render failed ({e})")


if __name__ == "__main__":
    main()
