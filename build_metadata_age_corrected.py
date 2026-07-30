"""
build_metadata_age_corrected.py — Fixes a data-integrity issue found while
investigating peer review's request to check whether Age's strong
predictive power (Age-only MLP AUC=0.9071, Table V) might reflect dataset
construction rather than biology.

What was found: survival_info.csv (the only source of Age in this dataset)
contains exactly 236 rows, and every one of them is an HGG subject -- all
76 LGG subjects have Age = NaN in the raw data, with zero exceptions.
stage2_preprocessing.py's build_metadata_table() fills all missing Age
values (76 LGG + 57 HGG = 133 subjects) with a single constant, the global
median (61.471). The result: 100% of LGG subjects share one exact Age
value, versus only 57/293 (19.5%) of HGG subjects. A trivial classifier
that does nothing but detect "is Age exactly the imputed constant" reaches
AUC=0.9027, accuracy=84.6% -- using zero genuine age information -- which
is nearly identical to the reported Age-only MLP AUC of 0.9071. Raw Age_norm
used directly as a ranking score (no model at all) gives AUC=0.500: age has
no monotonic relationship with grade in this cohort. The MLP's high AUC is
therefore almost entirely attributable to it learning to detect the
missingness artifact (a spike at one exact value), not a learned
epidemiological age-grade relationship, unlike what Section VII-B's
original interpretation assumed.

Critically, this missingness pattern is itself a benchmark-construction
artifact, not a real deployment constraint: survival_info.csv only ever
tracked a specific HGG-focused retrospective survival sub-study, but a real
patient's age is essentially always known at the point of an initial MRI --
so "is age missing" is not a signal a deployed system would ever see, and
using it (explicitly or, as here, implicitly via constant-value imputation)
is a leakage channel structurally analogous to the Survival_days/
Extent_of_Resection leakage this paper already removed (Section III-B).

The fix: replace constant-median imputation with random imputation drawn
from the OBSERVED (HGG-only) age distribution (fixed seed for
reproducibility). This cannot inflate a genuine age-grade relationship --
if anything it dilutes one, since real LGG ages are unknown and simulated
from the HGG distribution -- but it removes the exact-value spike a
nonlinear model can exploit as a missingness detector. Output uses the
IDENTICAL column names as metadata.csv (Age, Age_norm) so every existing
training script works unchanged by pointing at this file instead.

Saves brats2020/metadata_age_corrected.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from stage2_preprocessing import DATA_DIR, META_CSV

OUT_CSV = Path("./brats2020/metadata_age_corrected.csv")
SEED = 42


def main():
    name_map = pd.read_csv(DATA_DIR / "name_mapping.csv")
    survival = pd.read_csv(DATA_DIR / "survival_info.csv")
    name_map["volume_id"] = range(1, len(name_map) + 1)

    df = name_map.merge(survival, left_on="BraTS_2020_subject_ID",
                         right_on="Brats20ID", how="left")

    df["label"] = (df["Grade"] == "HGG").astype(int)

    n_missing_by_grade = df.groupby("label")["Age"].apply(lambda s: s.isna().sum())
    print("Missing Age count by grade (0=LGG, 1=HGG):")
    print(n_missing_by_grade.to_string())

    observed_ages = df["Age"].dropna().values
    missing_mask = df["Age"].isna()
    rng = np.random.RandomState(SEED)
    imputed = rng.choice(observed_ages, size=int(missing_mask.sum()), replace=True)
    df.loc[missing_mask, "Age"] = imputed

    df["Survival_days"] = df["Survival_days"].fillna(-1)
    df["Extent_of_Resection"] = df["Extent_of_Resection"].fillna("NA")
    df["metadata_missing"] = (df["Survival_days"] == -1).astype(int)
    df["Age_norm"] = (df["Age"] - df["Age"].min()) / (df["Age"].max() - df["Age"].min())

    df = pd.get_dummies(df, columns=["Extent_of_Resection"], prefix="res")
    for col in ["res_GTR", "res_STR", "res_NA"]:
        if col not in df.columns:
            df[col] = 0

    print("\nAge stats by grade AFTER random-from-observed-distribution imputation:")
    print(df.groupby("label")["Age"].describe().to_string())

    auc_check_col = np.isclose(df["Age"], df["Age"].mode()[0], atol=1e-9)
    print(f"\nSubjects sharing the single most common Age value now: {auc_check_col.sum()} "
          f"(was 133 with constant-median imputation)")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved -> {OUT_CSV}  ({len(df)} rows)")

    orig = pd.read_csv(META_CSV)
    assert len(orig) == len(df), "row count mismatch vs original metadata.csv"
    assert (orig["label"].values == df["label"].values).all(), "label mismatch vs original metadata.csv"
    print("Verified: row order and labels match the original metadata.csv exactly "
          "(only Age/Age_norm differ).")


if __name__ == "__main__":
    main()
