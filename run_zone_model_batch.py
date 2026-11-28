"""Runs run_zone_model.py as a subprocess per patient (per-patient process
isolation -- learned the hard way in Stage 1's own batch runner and again
here: this login node's memory availability is inconsistent enough that
looping model inference in one long-lived process risks compounding
failures) across every patient already validated in
outputs/batch_summary.csv (Stage 1's point-affine fit).
"""
import os
import subprocess
import sys

import pandas as pd

import tcia_loader as tl


def main():
    summary = pd.read_csv("outputs/batch_summary.csv")
    patients = summary[summary["status"] == "ok"]["patient"].tolist()

    for pid in patients:
        # Resume support: the batch has died mid-run before (background
        # process doesn't survive a full session/sandbox teardown, unlike
        # a simple HUP) -- don't redo patients already saved.
        if os.path.exists(f"outputs/zone_label_mri/{pid}_zone_label.npz"):
            print(f"=== {pid} === already done, skipping", flush=True)
            continue
        df = tl.load_biopsy_points(pid)
        us_series = df["Series Instance UID (US)"].value_counts().idxmax()
        mr_series = df.loc[df["Series Instance UID (US)"] == us_series,
                            "Series Instance UID (MRI)"].dropna().unique()[0]
        print(f"=== {pid} ===", flush=True)
        try:
            proc = subprocess.run(
                [sys.executable, "run_zone_model.py", pid, "--mr-series", mr_series],
                timeout=900,
            )
            print(f"{pid}: exit={proc.returncode}", flush=True)
        except subprocess.TimeoutExpired:
            # A per-patient timeout used to be an uncaught exception that
            # killed the whole batch (lost all remaining patients) --
            # patient 0019 did this. Skip and keep going instead.
            print(f"{pid}: TIMED OUT after 900s, skipping", flush=True)


if __name__ == "__main__":
    main()
