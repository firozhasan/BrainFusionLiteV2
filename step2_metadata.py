import re
import pandas as pd
from pathlib import Path


TRAINING_DIR = Path("./brats2020/BraTS2020_training_data/content/data")
OUTPUT_CSV = Path("./brats2020/metadata.csv")


def load_and_merge():
    name_map = pd.read_csv(TRAINING_DIR / "name_mapping.csv")
    survival = pd.read_csv(TRAINING_DIR / "survival_info.csv")

    print(f"name_mapping.csv : {len(name_map)} rows, columns: {list(name_map.columns)}")
    print(f"survival_info.csv: {len(survival)} rows, columns: {list(survival.columns)}")

    # volume_id is 1-indexed, matching H5 filenames: volume_{volume_id}_slice_{n}.h5
    name_map["volume_id"] = range(1, len(name_map) + 1)

    df = name_map.merge(
        survival,
        left_on="BraTS_2020_subject_ID",
        right_on="Brats20ID",
        how="left",
    )
    return df


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    df["label"] = (df["Grade"] == "HGG").astype(int)  # 1=HGG, 0=LGG
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # Extract leading digits from any string values (e.g. "ALIVE (361 days later)" → 361)
    def _parse_days(v):
        if pd.isna(v):
            return -1
        m = re.search(r"\d+", str(v))
        return float(m.group()) if m else -1

    df["Survival_days"] = df["Survival_days"].apply(_parse_days)
    df["Extent_of_Resection"] = df["Extent_of_Resection"].fillna("NA")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    age_min = df["Age"].min()
    age_max = df["Age"].max()
    df["Age_norm"] = (df["Age"] - age_min) / (age_max - age_min)

    df = pd.get_dummies(df, columns=["Extent_of_Resection"], prefix="res")

    # Ensure all three resection columns always exist (some splits may miss a category)
    for col in ["res_GTR", "res_STR", "res_NA"]:
        if col not in df.columns:
            df[col] = 0

    # Add a flag for rows where survival metadata was originally missing
    df["metadata_missing"] = (df["Survival_days"] == -1).astype(int)

    return df


def summarise(df: pd.DataFrame):
    print("\n--- Class distribution ---")
    print(df["label"].value_counts().rename({1: "HGG", 0: "LGG"}))

    print("\n--- Missing values after imputation ---")
    print(df.isnull().sum()[df.isnull().sum() > 0].to_string() or "None")

    print("\n--- Feature columns ---")
    meta_cols = ["Age_norm", "Survival_days", "res_GTR", "res_STR", "res_NA", "metadata_missing"]
    print(df[meta_cols].describe().round(3).to_string())


def main():
    if not TRAINING_DIR.exists():
        print(f"ERROR: {TRAINING_DIR} not found. Run step1_download.py first.")
        return

    df = load_and_merge()
    df = encode_labels(df)
    df = handle_missing(df)
    df = engineer_features(df)
    summarise(df)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows -> {OUTPUT_CSV.resolve()}")
    print("Proceed to Step 3.")


if __name__ == "__main__":
    main()
