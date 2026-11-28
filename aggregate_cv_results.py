"""Aggregates the 5 fold_result.json outputs from submit_stage2c_cv.sh
into a mean +/- std, to compare against the single-split numbers
(row-axis 0.4260, original frame-axis 0.4399) and see whether that
difference is real or just which patients landed in one fixed val split."""
import glob
import json

import numpy as np

CLASS_NAMES = ["background", "PZ", "TZ", "urethra", "AFMS"]


def main():
    files = sorted(glob.glob("outputs/zone_seg_checkpoints_cv_fold*/fold_result.json"))
    results = [json.load(open(f)) for f in files]
    if not results:
        print("no fold_result.json files found yet")
        return

    print(f"{len(results)} folds found")
    all_val_patients = set()
    mean_dices = []
    per_class = np.zeros((len(results), 5))
    for r in results:
        print(f"  fold {r['fold']}: {r['n_val_patients']} val patients, "
              f"best mean val Dice {r['best_mean_val_dice']:.4f}")
        mean_dices.append(r["best_mean_val_dice"])
        per_class[r["fold"]] = r["best_val_dice_per_class"]
        all_val_patients |= set(r["val_patients"])

    mean_dices = np.array(mean_dices)
    print(f"\ncovers {len(all_val_patients)} unique patients across folds "
          f"(should be all 30 once all 5 folds are done)")
    print(f"\nmean Dice across folds: {mean_dices.mean():.4f} +/- {mean_dices.std():.4f}")
    print(f"range: {mean_dices.min():.4f} - {mean_dices.max():.4f}")
    print(f"\nfor comparison, single-split numbers already have:")
    print(f"  row-axis single split:   0.4260")
    print(f"  frame-axis single split: 0.4399")
    print(f"\nper-class mean +/- std across folds:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:12s} {per_class[:, i].mean():.4f} +/- {per_class[:, i].std():.4f}")


if __name__ == "__main__":
    main()
