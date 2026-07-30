"""
failure_case_stratification.py — Addresses the peer-review request for
"failure-case stratification" (item 8), reusing the corrected-age
deployable model's pooled out-of-fold predictions (calibration_correction.py)
rather than retraining anything.

Breaks down correct vs. incorrect predictions by site/vintage, true grade,
and age, to check whether errors are concentrated in particular subgroups
rather than spread uniformly -- and specifically whether age itself
predicts which cases the model gets wrong (it should not, if age truly
carries little independent signal post-correction, Section VI-D2).

Results saved to brats2020/results/failure_case_stratification_results.json.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

RESULTS_DIR = Path("./brats2020/results")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")


def assign_site_group(subject_id_2017: str) -> str:
    if pd.isna(subject_id_2017):
        return "BraTS2020_new"
    parts = str(subject_id_2017).split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def main():
    with open(RESULTS_DIR / "calibration_correction_results.json") as f:
        cal = json.load(f)

    df = pd.read_csv(CORRECTED_CSV)
    idx = cal["idx"]
    probs = np.array(cal["probs_raw"])
    labels = np.array(cal["labels"])
    preds = (probs >= 0.5).astype(int)

    sub = df.iloc[idx].copy().reset_index(drop=True)
    sub["prob"] = probs
    sub["true_label"] = labels
    sub["pred_label"] = preds
    sub["correct"] = sub["true_label"] == sub["pred_label"]
    sub["site_group"] = sub["BraTS_2017_subject_ID"].apply(assign_site_group)

    overall_acc = float(sub["correct"].mean())
    by_site = sub.groupby("site_group")["correct"].agg(["mean", "count"])
    by_grade = sub.groupby("true_label")["correct"].agg(["mean", "count"])
    age_by_correctness = sub.groupby("correct")["Age"].describe()

    fn = sub[(sub["true_label"] == 1) & (sub["pred_label"] == 0)]
    fp = sub[(sub["true_label"] == 0) & (sub["pred_label"] == 1)]

    print(f"Overall accuracy: {overall_acc:.4f}\n")
    print("=== Accuracy by site ===")
    print(by_site.to_string())
    print("\n=== Accuracy by true grade (0=LGG, 1=HGG) ===")
    print(by_grade.to_string())
    print("\n=== Age: correct vs incorrect ===")
    print(age_by_correctness.to_string())
    print("\nMissed HGG (false negatives) by site:")
    print(fn["site_group"].value_counts().to_string())
    print("\nLGG called HGG (false positives) by site:")
    print(fp["site_group"].value_counts().to_string())

    results = {
        "overall_accuracy": overall_acc,
        "accuracy_by_site": by_site.reset_index().to_dict(orient="records"),
        "accuracy_by_grade": by_grade.reset_index().to_dict(orient="records"),
        "age_mean_correct": float(sub[sub["correct"]]["Age"].mean()),
        "age_mean_incorrect": float(sub[~sub["correct"]]["Age"].mean()),
        "age_std_correct": float(sub[sub["correct"]]["Age"].std()),
        "age_std_incorrect": float(sub[~sub["correct"]]["Age"].std()),
        "false_negatives_by_site": fn["site_group"].value_counts().to_dict(),
        "false_positives_by_site": fp["site_group"].value_counts().to_dict(),
        "n_false_negatives": int(len(fn)),
        "n_false_positives": int(len(fp)),
    }
    out_file = RESULTS_DIR / "failure_case_stratification_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
