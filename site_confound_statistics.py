"""
site_confound_statistics.py — Age-by-site and grade-by-site statistical
sensitivity analyses, implementing the peer-review action item: "include
age-by-site, grade-by-site, and scanner/site sensitivity analyses" (the
"source-held-out testing" half of the same comment is answered separately
by leave_site_out_validation.py / Section VI-H; the model-performance-by-
site half, "scanner/site sensitivity," is already computed by
site_stratified_validation.py -- this script adds the two analyses that
were not yet performed anywhere in the codebase).

Why age-by-site matters specifically, beyond the already-reported grade-
site confound: Age_norm is the ONLY metadata feature BrainFusionLite uses
(Section III-B). If age itself differs systematically by site independent
of grade, the metadata branch has a second, previously unexamined channel
through which it could learn to discriminate site rather than (or in
addition to) the epidemiological age-grade relationship the paper's
Section VII-B interpretation relies on. This script checks that directly
rather than assuming age is confound-free just because it survived the
leakage audit for a different reason (post-treatment availability).

Two analyses:
  1. Age-by-site: Kruskal-Wallis test of Age across the four site/vintage
     groups (i) overall and (ii) restricted to HGG-only subjects, since
     restricting to one grade isolates a site-driven age difference from
     the genuine, expected grade-driven one (HGG skews older). A
     significant HGG-only result would mean site predicts age even among
     same-grade subjects -- evidence of a second confound channel through
     the metadata branch itself, not only the image branch.
  2. Grade-by-site: formalizes the qualitative "grade is collinear with
     site" claim (Section III-E) as a chi-square test of independence plus
     Cramer's V effect size, at the four-group site/vintage granularity
     where cell counts are large enough for the test's assumptions to hold
     (the finer 11-group TCGA tissue-source-site breakdown has too many
     sparse/zero cells for a valid chi-square test and is already
     established qualitatively: all 11 sites are 100% grade-pure).

Results saved to brats2020/results/site_confound_statistics.json.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

META_CSV = Path("./brats2020/metadata.csv")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
RESULTS_DIR = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "site_confound_statistics.json"


def assign_site_group(subject_id_2017: str) -> str:
    # Mirrors extract_site() in site_stratified_validation.py and
    # assign_site_group() in leave_site_out_validation.py.
    if pd.isna(subject_id_2017):
        return "BraTS2020_new"
    parts = str(subject_id_2017).split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def cramers_v(chi2, n, r, c):
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrected-age", action="store_true")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = CORRECTED_CSV if args.corrected_age else META_CSV
    print(f"Metadata source: {csv_path}", flush=True)
    df = pd.read_csv(csv_path)
    df["site_group"] = df["BraTS_2017_subject_ID"].apply(assign_site_group)
    df["grade_str"] = df["label"].map({1: "HGG", 0: "LGG"})

    sites = ["2013", "BraTS2020_new", "CBICA", "TCIA"]
    results = {}

    # -----------------------------------------------------------------
    # 1. Age-by-site
    # -----------------------------------------------------------------
    print("="*70, flush=True)
    print("  AGE-BY-SITE", flush=True)
    print("="*70, flush=True)

    age_by_site = {}
    groups_all, groups_hgg = [], []
    for site in sites:
        sub = df[df["site_group"] == site]
        age_by_site[site] = {
            "n": int(len(sub)),
            "mean": float(sub["Age"].mean()),
            "median": float(sub["Age"].median()),
            "std": float(sub["Age"].std()),
        }
        print(f"  {site:<15} n={len(sub):<4} "
              f"mean_age={sub['Age'].mean():.1f} median={sub['Age'].median():.1f} "
              f"std={sub['Age'].std():.1f}", flush=True)
        groups_all.append(sub["Age"].values)
        hgg_sub = sub[sub["label"] == 1]
        groups_hgg.append(hgg_sub["Age"].values)

    kw_all = stats.kruskal(*groups_all)
    kw_hgg = stats.kruskal(*groups_hgg)
    print(f"\n  Kruskal-Wallis, Age ~ site (all grades):   "
          f"H={kw_all.statistic:.3f}, p={kw_all.pvalue:.2e}", flush=True)
    print(f"  Kruskal-Wallis, Age ~ site (HGG-only, n={sum(len(g) for g in groups_hgg)}): "
          f"H={kw_hgg.statistic:.3f}, p={kw_hgg.pvalue:.2e}", flush=True)

    # Secondary two-group check within LGG only: 2013 (n=10) vs TCIA (n=65)
    # are the only two site groups with enough LGG subjects for this.
    lgg_2013 = df[(df["site_group"] == "2013") & (df["label"] == 0)]["Age"].values
    lgg_tcia = df[(df["site_group"] == "TCIA") & (df["label"] == 0)]["Age"].values
    mw_lgg = stats.mannwhitneyu(lgg_2013, lgg_tcia, alternative="two-sided")
    print(f"  Mann-Whitney U, Age ~ site (LGG-only, 2013 n={len(lgg_2013)} vs "
          f"TCIA n={len(lgg_tcia)}): U={mw_lgg.statistic:.1f}, p={mw_lgg.pvalue:.3f}", flush=True)

    results["age_by_site"] = {
        "per_site": age_by_site,
        "kruskal_wallis_all_grades": {"H": float(kw_all.statistic), "p": float(kw_all.pvalue)},
        "kruskal_wallis_hgg_only": {"H": float(kw_hgg.statistic), "p": float(kw_hgg.pvalue),
                                     "n": int(sum(len(g) for g in groups_hgg))},
        "mann_whitney_lgg_only_2013_vs_tcia": {
            "U": float(mw_lgg.statistic), "p": float(mw_lgg.pvalue),
            "n_2013": int(len(lgg_2013)), "n_tcia": int(len(lgg_tcia)),
        },
    }

    # -----------------------------------------------------------------
    # 2. Grade-by-site
    # -----------------------------------------------------------------
    print(f"\n{'='*70}", flush=True)
    print("  GRADE-BY-SITE", flush=True)
    print("="*70, flush=True)

    contingency = pd.crosstab(df["site_group"], df["grade_str"])
    contingency = contingency.reindex(sites)
    print(contingency.to_string(), flush=True)

    chi2, p_chi2, dof, expected = stats.chi2_contingency(contingency.values)
    v = cramers_v(chi2, contingency.values.sum(), *contingency.shape)
    print(f"\n  Chi-square test of independence (site x grade): "
          f"chi2={chi2:.2f}, dof={dof}, p={p_chi2:.2e}", flush=True)
    print(f"  Cramer's V = {v:.3f} (0=independent, 1=perfectly determined)", flush=True)
    print(f"  Min expected cell count = {expected.min():.2f} "
          f"({'test assumptions hold' if expected.min() >= 5 else 'WARNING: below 5, interpret cautiously'})", flush=True)

    results["grade_by_site"] = {
        "contingency_table": contingency.to_dict(),
        "chi2": float(chi2), "dof": int(dof), "p": float(p_chi2),
        "cramers_v": v, "min_expected_cell_count": float(expected.min()),
        "note": "Finer 11-group TCGA tissue-source-site breakdown (Section III-E) is not "
                "re-tested here: with many single-digit/zero-count cells it would violate "
                "chi-square's expected-count assumption, and the confound there is already "
                "established exactly (all 11 sites are 100% grade-pure) rather than needing "
                "a significance test.",
    }

    out_file = RESULTS_DIR / "site_confound_statistics_corrected.json" if args.corrected_age else RESULTS_FILE
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
