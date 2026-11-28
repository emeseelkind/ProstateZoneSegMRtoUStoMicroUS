"""Validates Stage 1's propagated zone labels against TCIA's own `Core
Label` field -- the same systematic-biopsy-position-implies-PZ convention
`../ProstateZonesPRIMUS/sample_id_zone.py` uses for OPTIMUM, with the
SAME caveat already flagged there by the clinician: a systematic position
code says where the biopsy was AIMED, not a verified histological zone.
Treat this as a directional sanity check, not a clean ground-truth eval.

Non-circular by construction: for each core, the MRI->US affine used to
place that core's point is fit EXCLUDING that core (leave-one-out) --
same logic as `fit_point_affine.leave_one_out_residuals`, just also
keeping the fitted transform instead of only its residual distance.

Lookup is done in MRI space (not by warping the whole zone volume): invert
the LOO affine, map the core's recorded US-space coordinate back into
MRI physical space, convert to an MRI voxel index, and read the zone
label there directly -- cheaper than warping per core, and exactly
equivalent to doing the lookup in US space.
"""
import argparse

import numpy as np

import tcia_loader as tl
from fit_point_affine import extract_point_pairs, fit_affine

CLASSES = {1: "peripheral_zone", 2: "transition_zone", 3: "urethra", 4: "anterior_fibromuscular_stroma"}

SYSTEMATIC_LABELS = {
    "LEFT APEX", "RIGHT APEX", "LEFT BASE", "RIGHT BASE", "LEFT MID", "RIGHT MID",
    "LEFT LATERAL BASE", "RIGHT LATERAL BASE", "LEFT LATERAL MID", "RIGHT LATERAL MID",
    "LEFT LATERAL APEX", "RIGHT LATERAL APEX",
}  # all PZ by sextant/12-core protocol design, same convention as OPTIMUM's RLA/LMM/etc


def classify_core_label(label):
    if label in SYSTEMATIC_LABELS:
        return "peripheral_zone"
    return "unknown"  # TARGET OR PRIOR POSITIVE / EXTRA -- no presumed zone from the label alone


def validate_patient(patient_id, us_series, zone_label, mr_affine):
    df = tl.load_biopsy_points(patient_id)
    df = df[df["Series Instance UID (US)"] == us_series].reset_index(drop=True)

    mri_cols = ["Bx Tip X (MRI Coord)", "Bx Tip Y (MRI Coord)", "Bx Tip Z (MRI Coord)"]
    us_cols = ["Bx Tip X (US Coord)", "Bx Tip Y (US Coord)", "Bx Tip Z (US Coord)"]
    all_mri, all_us = extract_point_pairs(df, us_series)  # tip+base, for fitting only

    mri_to_vox = np.linalg.inv(mr_affine)
    results = []
    for i, row in df.iterrows():
        expected = classify_core_label(row["Core Label"])
        if expected == "unknown":
            continue
        mri_pt = row[mri_cols].to_numpy(dtype=float)
        us_pt = row[us_cols].to_numpy(dtype=float)
        if np.any(mri_pt <= -999) or np.any(us_pt <= -999):
            continue

        # leave-one-out: exclude this core's OWN tip+base rows from the fit
        keep = ~np.all(np.isclose(all_mri, mri_pt), axis=1)
        if keep.sum() < 4:
            continue
        loo_affine = fit_affine(all_mri[keep], all_us[keep])
        us_to_mri = np.linalg.inv(loo_affine)

        mri_pred = (us_to_mri @ np.append(us_pt, 1.0))[:3]
        vox = np.round((mri_to_vox @ np.append(mri_pred, 1.0))[:3]).astype(int)
        if np.any(vox < 0) or np.any(vox >= np.array(zone_label.shape)):
            predicted_class_id = 0
        else:
            predicted_class_id = int(zone_label[vox[0], vox[1], vox[2]])
        predicted = CLASSES.get(predicted_class_id, "background")

        results.append({
            "patient": patient_id, "core_label": row["Core Label"],
            "expected": expected, "predicted": predicted, "agree": predicted == expected,
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patients", nargs="+")
    args = ap.parse_args()

    all_results = []
    for pid in args.patients:
        try:
            zone_data = np.load(f"outputs/zone_label_mri/{pid}_zone_label.npz")
        except FileNotFoundError:
            print(f"{pid}: no zone label yet, skipping")
            continue
        zone_label, mr_affine = zone_data["zone_label"], zone_data["affine"]

        df = tl.load_biopsy_points(pid)
        us_series = df["Series Instance UID (US)"].value_counts().idxmax()
        results = validate_patient(pid, us_series, zone_label, mr_affine)
        all_results.extend(results)
        if results:
            agree = sum(r["agree"] for r in results) / len(results)
            print(f"{pid}: n={len(results)} agreement={agree:.2f}")

    if all_results:
        import pandas as pd
        rdf = pd.DataFrame(all_results)
        rdf.to_csv("outputs/zone_agreement.csv", index=False)
        print(f"\nOVERALL: n={len(rdf)} agreement={rdf['agree'].mean():.3f}")
        print(rdf["predicted"].value_counts())


if __name__ == "__main__":
    main()
