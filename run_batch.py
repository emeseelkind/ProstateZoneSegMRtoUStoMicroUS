"""Runs fit_point_affine.py as a separate subprocess per patient (each
patient's run got OOM-killed on this login node when looped in-process --
trimesh's mesh voxelization doesn't release memory cleanly between calls;
a fresh subprocess per patient sidesteps that cleanly) and collects
results into outputs/batch_summary.csv.
"""
import re
import subprocess
import sys

import tcia_loader as tl

N_PATIENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 15

RESID_RE = re.compile(r"mean=([\d.]+) median=([\d.]+) max=([\d.]+)")
DICE_RE = re.compile(r"Dice.*?: ([\d.]+)")
NPTS_RE = re.compile(r"^(\d+) tip\+base")


def main():
    rows = []
    for i in range(1, N_PATIENTS + 1):
        pid = f"Prostate-MRI-US-Biopsy-{i:04d}"
        try:
            df = tl.load_biopsy_points(pid)
        except Exception as e:
            rows.append({"patient": pid, "status": f"no biopsy rows: {e}"})
            continue
        if len(df) == 0:
            rows.append({"patient": pid, "status": "no biopsy rows"})
            continue
        # Some patients have multiple biopsy sessions, each its own
        # (MR series, US series) pair -- NOT independent choices. Picking
        # "most common US series" and "first MR series" separately (an
        # earlier version of this script did that) can silently pair an
        # MR volume from one session with point correspondences from a
        # different session, giving a transform fit for the wrong volume
        # entirely (reproduced: patient 0007, Dice 0.0 from exactly this).
        # Pick the US series first, then take ITS matching MR series from
        # the same rows.
        us_series = df["Series Instance UID (US)"].value_counts().idxmax()
        mr_opts = df.loc[df["Series Instance UID (US)"] == us_series,
                          "Series Instance UID (MRI)"].dropna().unique()
        if len(mr_opts) == 0:
            rows.append({"patient": pid, "status": "no MRI series UID"})
            continue
        mr_series = mr_opts[0]

        proc = subprocess.run(
            [sys.executable, "fit_point_affine.py", pid,
             "--mr-series", mr_series, "--us-series", us_series],
            capture_output=True, text=True, timeout=180,
        )
        out = proc.stdout
        if proc.returncode != 0:
            rows.append({"patient": pid, "status": f"FAILED rc={proc.returncode}: "
                                                     f"{proc.stderr.strip()[-300:]}"})
            continue
        npts_m = NPTS_RE.search(out)
        resid_m = RESID_RE.search(out)
        dice_m = DICE_RE.search(out)
        if not (npts_m and resid_m and dice_m):
            rows.append({"patient": pid, "status": f"could not parse output: {out[-300:]}"})
            continue
        rows.append({
            "patient": pid, "status": "ok", "n_points": int(npts_m.group(1)),
            "resid_mean_mm": float(resid_m.group(1)), "resid_median_mm": float(resid_m.group(2)),
            "resid_max_mm": float(resid_m.group(3)), "dice": float(dice_m.group(1)),
        })
        print(rows[-1], flush=True)

    import pandas as pd
    out_df = pd.DataFrame(rows)
    out_df.to_csv("outputs/batch_summary.csv", index=False)
    ok = out_df[out_df["status"] == "ok"]
    print(f"\n{len(ok)}/{len(out_df)} patients succeeded")
    if len(ok):
        print(ok[["resid_mean_mm", "resid_median_mm", "dice"]].describe())


if __name__ == "__main__":
    main()
