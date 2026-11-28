"""GPU batch driver for the full 842-patient (all TCIA MR-annotated
patients, no US pairing needed) zone-label run. Patient list + MR series
come from enumerate_mr_prostate_series.py's output
(outputs/all_mri_zone_labels/patient_mr_series.csv), not biopsy.xlsx/US
matching like the original 30-patient run_zone_model_batch.py.

Per-patient subprocess isolation (same reasoning as the original batch
runner: this login/compute node's memory behavior is inconsistent enough
that a long-lived single process risks compounding failures across
hundreds of patients). Shard-striped across SLURM array tasks so wall-clock
scales with array size, each task handling patients[task_id::n_tasks] --
striping (not contiguous chunks) spreads any per-patient runtime variance
evenly across shards rather than letting one shard draw all the slow cases.

Resume-safe: skips any patient whose output .npz already exists, so a
re-submission after a partial failure/timeout only redoes what's missing.
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

OUT_DIR = "outputs/all_mri_zone_labels"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--patient-list", default=os.path.join(OUT_DIR, "patient_mr_series.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.patient_list)
    df = df.dropna(subset=["mr_series"])
    patients = df.to_dict("records")[args.task_id::args.n_tasks]
    print(f"task {args.task_id}/{args.n_tasks}: {len(patients)} patients assigned", flush=True)

    n_ok, n_skip, n_fail, n_timeout = 0, 0, 0, 0
    for row in patients:
        pid, mr_series = row["patient"], row["mr_series"]
        out_path = os.path.join(OUT_DIR, f"{pid}_zone_label.npz")
        if os.path.exists(out_path):
            n_skip += 1
            continue
        print(f"=== {pid} ===", flush=True)
        try:
            proc = subprocess.run(
                [sys.executable, "run_zone_model.py", pid, "--mr-series", mr_series,
                 "--device", args.device, "--out-dir", OUT_DIR],
                timeout=args.timeout,
            )
            if proc.returncode == 0:
                n_ok += 1
            else:
                n_fail += 1
            print(f"{pid}: exit={proc.returncode}", flush=True)
        except subprocess.TimeoutExpired:
            n_timeout += 1
            print(f"{pid}: TIMED OUT after {args.timeout}s, skipping", flush=True)

    print(f"\ntask {args.task_id} done: {n_ok} ok, {n_skip} already done, "
          f"{n_fail} failed, {n_timeout} timed out", flush=True)


if __name__ == "__main__":
    main()
