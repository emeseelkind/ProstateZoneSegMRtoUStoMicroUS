"""Tests the BPH hypothesis directly: does per-patient PZ-agreement
(outputs/zone_agreement.csv, written by validate_zone_agreement.py)
correlate with that patient's own recorded Prostate Volume (CC) from
biopsy.xlsx? A real, measured number -- not a visual guess from one slice
like the patient-0001 finding was.
"""
import numpy as np
import pandas as pd

import tcia_loader as tl


def main():
    agree_df = pd.read_csv("outputs/zone_agreement.csv")
    per_patient = agree_df.groupby("patient")["agree"].agg(["mean", "count"]).reset_index()
    per_patient.columns = ["patient", "agreement", "n_cores"]

    volumes = []
    for pid in per_patient["patient"]:
        df = tl.load_biopsy_points(pid)
        vol = df["Prostate Volume (CC)"].dropna()
        volumes.append(float(vol.iloc[0]) if len(vol) else np.nan)
    per_patient["prostate_volume_cc"] = volumes

    per_patient = per_patient.dropna(subset=["prostate_volume_cc"])
    print(per_patient.sort_values("prostate_volume_cc").to_string(index=False))

    if len(per_patient) >= 4:
        r = np.corrcoef(per_patient["prostate_volume_cc"], per_patient["agreement"])[0, 1]
        print(f"\nPearson r (prostate volume vs. PZ agreement): {r:.3f}  (n={len(per_patient)})")
        median_vol = per_patient["prostate_volume_cc"].median()
        small = per_patient[per_patient["prostate_volume_cc"] <= median_vol]
        large = per_patient[per_patient["prostate_volume_cc"] > median_vol]
        print(f"small/normal-volume half (<= {median_vol:.0f}cc, n={len(small)}): "
              f"mean agreement = {small['agreement'].mean():.3f}")
        print(f"large-volume half (> {median_vol:.0f}cc, n={len(large)}): "
              f"mean agreement = {large['agreement'].mean():.3f}")

    per_patient.to_csv("outputs/volume_agreement_correlation.csv", index=False)


if __name__ == "__main__":
    main()
