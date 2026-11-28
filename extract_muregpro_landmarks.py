"""Step 0 (shared by both the `gmm_fem` mu-RegPro validation and the
US-multiGradICON reproduction): extracts mu-RegPro's 5 landmark-channel
centroids into physical-space MR/US point pairs, the real registration
ground truth this dataset ships (see muregpro_loader.py's docstring for how
the channel-matching was confirmed).

A landmark only becomes a usable point pair if it has nonzero voxels in
BOTH that case's MR and US label channel -- some cases are missing a
landmark in one or both modalities (seen directly during exploration,
e.g. channel 6 absent in both MR and US together for some cases); those
are dropped per-case, not imputed.

Output: outputs/muregpro_landmarks.csv, columns:
  split, case_id, channel, mr_x, mr_y, mr_z, us_x, us_y, us_z  (all mm)
"""
import os

import pandas as pd

import muregpro_loader as ml

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "muregpro_landmarks.csv")


def main():
    rows = []
    n_cases_total = 0
    n_cases_with_any = 0
    for split in ("train", "val"):
        cases = ml.list_cases(split)
        for case_id in cases:
            n_cases_total += 1
            mr_lm = ml.landmark_centroids_phys(case_id, split, "mr")
            us_lm = ml.landmark_centroids_phys(case_id, split, "us")
            shared = sorted(set(mr_lm) & set(us_lm))
            if shared:
                n_cases_with_any += 1
            for ch in shared:
                rows.append({
                    "split": split, "case_id": case_id, "channel": ch,
                    "mr_x": mr_lm[ch][0], "mr_y": mr_lm[ch][1], "mr_z": mr_lm[ch][2],
                    "us_x": us_lm[ch][0], "us_y": us_lm[ch][1], "us_z": us_lm[ch][2],
                })
            missing_mr = set(range(1, ml.N_LANDMARK_CHANNELS + 1)) - set(mr_lm)
            missing_us = set(range(1, ml.N_LANDMARK_CHANNELS + 1)) - set(us_lm)
            if missing_mr or missing_us:
                print(f"{split}/{case_id}: missing in MR={sorted(missing_mr)}, "
                      f"missing in US={sorted(missing_us)}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"\n{n_cases_with_any}/{n_cases_total} cases have >=1 usable landmark pair")
    print(f"{len(df)} total landmark point pairs across all cases -> saved {OUT_PATH}")
    print(df.groupby("split")["case_id"].nunique().rename("cases_with_landmarks"))
    print(df.groupby("split").size().rename("point_pairs"))


if __name__ == "__main__":
    main()
