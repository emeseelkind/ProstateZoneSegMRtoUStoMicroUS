"""Enumerates every TCIA patient's MR series UID that has a 'Prostate'
segment in its SEG object -- decoupled from biopsy.xlsx/US pairing (unlike
run_zone_model_batch.py's original 30-patient list, which derived mr_series
from the US-series match). Needed because this run covers all 842
MR-annotated patients, most of which have no US biopsy correspondence row
at all.

Reads only SEG headers (stop_before_pixels=True, no pixel/geometry
reconstruction -- that happens later, per-patient, in run_zone_model.py) --
cheap, CPU-only.
"""
import os

import pydicom
import pandas as pd

DICOM_ROOT = "/datasets/exactvu_pca/TCIA-Prostate-MR-US-Fusion/dicom"


def find_mr_series_with_prostate_seg(patient_id):
    patient_root = os.path.join(DICOM_ROOT, patient_id)
    for study_uid in os.listdir(patient_root):
        study_dir = os.path.join(patient_root, study_uid)
        if not os.path.isdir(study_dir):
            continue
        for name in os.listdir(study_dir):
            if not name.startswith("SEG_"):
                continue
            seg_dir = os.path.join(study_dir, name)
            fname = os.listdir(seg_dir)[0]
            try:
                ds = pydicom.dcmread(os.path.join(seg_dir, fname), stop_before_pixels=True)
            except Exception as e:
                continue
            labels = [getattr(s, "SegmentLabel", None) for s in getattr(ds, "SegmentSequence", [])]
            if "Prostate" not in labels:
                continue
            try:
                ref_series = ds.ReferencedSeriesSequence[0].SeriesInstanceUID
            except Exception:
                continue
            return ref_series
    return None


def main():
    patients = sorted(os.listdir(DICOM_ROOT))
    rows = []
    for i, pid in enumerate(patients):
        mr_series = find_mr_series_with_prostate_seg(pid)
        rows.append({"patient": pid, "mr_series": mr_series})
        if mr_series is None:
            status = "no Prostate SEG found"
        else:
            status = "ok"
        if (i + 1) % 50 == 0 or mr_series is not None and len([r for r in rows if r["mr_series"]]) % 50 == 1:
            print(f"{i+1}/{len(patients)}: {pid} -> {status}", flush=True)

    df = pd.DataFrame(rows)
    out_path = "outputs/all_mri_zone_labels/patient_mr_series.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    n_ok = df["mr_series"].notna().sum()
    print(f"\n{n_ok}/{len(df)} patients have a Prostate-segment MR series -> saved {out_path}")


if __name__ == "__main__":
    main()
