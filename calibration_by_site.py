"""
calibration_by_site.py -- Peer review noted that pooled ECE/Brier (Table
X-B) could look acceptable while masking degraded calibration within a
specific site/source group, particularly given this paper's own documented
site/vintage confound (Section VI-D). This script answers that directly: no
retraining is needed, since calibration_correction.py already saved every
subject's raw and isotonic-calibrated out-of-fold probability, indexed by
row position into metadata_age_corrected.csv. We join those probabilities to
each subject's site/vintage group (the same four-group assignment used
throughout this paper: 2013, CBICA, TCIA, BraTS2020-new) and recompute ECE
and Brier score within each group separately, using the identical binning
and formula as calibration_correction.py's calibration_stats() so the
per-site numbers are directly comparable to the pooled ones already
reported.

Results saved to brats2020/results/calibration_by_site_results.json.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import brier_score_loss

CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
CALIB_RESULTS = Path("./brats2020/results/calibration_correction_results.json")
OUT_FILE = Path("./brats2020/results/calibration_by_site_results.json")


def assign_site_group(subject_id_2017: str) -> str:
    # Mirrors site_confound_statistics.py / leave_site_out_validation.py.
    if pd.isna(subject_id_2017):
        return "BraTS2020_new"
    parts = str(subject_id_2017).split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def calibration_stats(labels, probs, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(probs, bin_edges[1:-1])
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        n_b = mask.sum()
        if n_b == 0:
            continue
        conf = probs[mask].mean()
        acc = labels[mask].mean()
        ece += (n_b / len(probs)) * abs(acc - conf)
    # Brier score is a well-defined proper scoring rule even for a
    # single-class group (unlike AUC, which requires both classes to rank);
    # sklearn only needs both labels in `labels` if `pos_label` is ambiguous
    # with non-binary input, so pass pos_label explicitly to support the
    # all-HGG (CBICA) and near-all-HGG (BraTS2020-new) groups correctly.
    brier = float(brier_score_loss(labels, probs, pos_label=1))
    return float(ece), brier


def main():
    with open(CALIB_RESULTS) as f:
        calib = json.load(f)
    idx = np.array(calib["idx"])
    probs_raw = np.array(calib["probs_raw"])
    probs_cal = np.array(calib["probs_calibrated"])
    labels = np.array(calib["labels"])

    df = pd.read_csv(CORRECTED_CSV)
    df["site_group"] = df["BraTS_2017_subject_ID"].apply(assign_site_group)
    site_of_idx = df["site_group"].values[idx]

    pooled_ece_raw, pooled_brier_raw = calibration_stats(labels, probs_raw)
    pooled_ece_cal, pooled_brier_cal = calibration_stats(labels, probs_cal)
    print(f"Pooled (n={len(labels)}): uncalibrated ECE={pooled_ece_raw:.4f} Brier={pooled_brier_raw:.4f} | "
          f"isotonic-calibrated ECE={pooled_ece_cal:.4f} Brier={pooled_brier_cal:.4f}", flush=True)

    results = {"pooled": {"n": len(labels),
                           "uncalibrated": {"ece": pooled_ece_raw, "brier": pooled_brier_raw},
                           "isotonic_calibrated": {"ece": pooled_ece_cal, "brier": pooled_brier_cal}},
               "by_site": {}}

    print(f"\n{'='*75}\n  CALIBRATION BY SITE/VINTAGE GROUP\n{'='*75}", flush=True)
    for site in sorted(set(site_of_idx)):
        mask = site_of_idx == site
        n = int(mask.sum())
        n_hgg = int(labels[mask].sum())
        n_lgg = int(n - n_hgg)
        ece_raw, brier_raw = calibration_stats(labels[mask], probs_raw[mask])
        ece_cal, brier_cal = calibration_stats(labels[mask], probs_cal[mask])
        print(f"  {site:<16} n={n:<4} HGG={n_hgg:<4} LGG={n_lgg:<4}  "
              f"uncalib ECE={ece_raw:.4f} Brier={brier_raw:.4f}  |  "
              f"isotonic ECE={ece_cal:.4f} Brier={brier_cal:.4f}", flush=True)
        results["by_site"][site] = {
            "n": n, "n_hgg": n_hgg, "n_lgg": n_lgg,
            "uncalibrated": {"ece": ece_raw, "brier": brier_raw},
            "isotonic_calibrated": {"ece": ece_cal, "brier": brier_cal},
        }

    with open(OUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
