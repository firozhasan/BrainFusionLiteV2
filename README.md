# BrainFusionLite — Reproducibility Package

This repository contains every preprocessing, training, and analysis script behind *BrainFusionLite: A Lightweight Multimodal Fusion Framework for Brain Tumor Grading Under Leakage-Free, Segmentation-Free Evaluation*, plus fixed data splits and checkpoint identity hashes, so every reported number can be independently verified rather than taken on trust.

## Setup

```bash
pip install -r requirements.txt
```

Requires the public BraTS 2020 training set (Menze et al. 2015; Bakas et al. 2017), placed under `brats2020/BraTS2020_training_data/content/data/`. No additional data is used; no patient data beyond the public release is collected at any stage.

## Pipeline order

| Stage | Script | Produces |
|---|---|---|
| 1 | `step1_download.py`, `step2_metadata.py`, `step3_slice_selection.py` | Raw metadata, initial slice cache |
| 2 | `stage2_preprocessing.py` | `brats2020/metadata.csv`, `brats2020/best_slices_no_mask.json` (segmentation-free slice cache) |
| 2b | `build_metadata_age_corrected.py` | `brats2020/metadata_age_corrected.csv` — corrected age imputation (see below) |
| 3 | `stage3_model.py`, `baselines.py`, `ablation_study.py` | Core model, baselines, ablation training loops |
| — | `clinical_experiments.py` | Leakage-free (age-only) metadata results |
| — | `attention_correction_experiments.py` | Corrected spatial cross-attention results |
| — | `site_stratified_validation.py` | Site-stratified breakdown of the random-split model |
| — | `leave_site_out_validation.py` [`--corrected-age`] | Genuine leave-site-out retraining |
| — | `repeated_seeds_experiment.py`, `repeated_seeds_segfree.py` [`--corrected-age`] [`--epochs N`] | Multi-seed replication (oracle-slice and segmentation-free respectively); `--epochs 20` reruns under the hyperparameter-tuning winner into a separate `_20_epochs` checkpoint dir/results file |
| — | `hyperparameter_tuning.py` | Tunes (lr, epochs) on a dedicated inner train/val split (seed=12345, independent of every outer CV seed) |
| — | `ensemble_seeds.py`, `ensemble_seeds_tuned.py` | Leakage-free out-of-fold averaging across the 5 seeds' checkpoints (untuned / tuned config respectively) |
| — | `oracle_slice_corrected_retrain.py` | Oracle-slice fusion comparison (Concat/FiLM/BrainFusionLite), 2 seeds, corrected age |
| — | `site_confound_statistics.py` | Age-by-site / grade-by-site statistical tests |
| — | `age_site_bias_analysis.py` | Age+site-only baseline vs. fused model |
| — | `age_correction_retrain.py` | Quantifies the age-missingness artifact (see below) |
| — | `calibration_correction.py` | Isotonic recalibration of the corrected model |
| — | `calibration_by_site.py` | Recomputes ECE/Brier within each site/vintage group from `calibration_correction.py`'s saved out-of-fold probabilities (no retraining), answering whether pooled calibration is representative of every site |
| — | `modality_ablation_retrain.py` [`--seeds 123 2024 3407 9999`] | Controlled per-modality channel ablation; now replicated across all 5 of this paper's standard seeds (was seed 42 only), with results accumulated (not overwritten) across runs |
| — | `multislice_aggregation_probe.py` | Multi-slice inference-time aggregation probe (no retraining) |
| — | `multislice_model.py`, `multislice_trained_experiment.py` | Trained MultiSliceBrainFusionLiteV2 (3-slice window, end-to-end), 5-seed/5-fold protocol |
| — | `ensemble_seeds_multislice.py` | Leakage-free out-of-fold averaging across the 5 multi-slice seeds' checkpoints |
| — | `ensemble_paired_bootstrap.py` | Paired bootstrap significance test: multi-slice ensemble vs. untuned/tuned single-slice ensembles |
| — | `brats_2channel_control.py` | Trains a FLAIR+T1ce-only (2-channel) BrainFusionLiteV2 control, 5 seeds/5 folds, for a fair external-validation comparison |
| — | `ucsf_pdgm_preprocessing.py` | Downloads/preprocesses the UCSF-PDGM external cohort (Kaggle mirror) into the same segmentation-free 2-channel tensor format |
| — | `external_validation_ucsf_pdgm.py` | Genuine external validation: BraTS-trained 2-channel control evaluated on UCSF-PDGM, zero retraining |
| — | `compute_2channel_internal_sensitivity.py` | Reconstructs genuine out-of-fold HGG/LGG sensitivity and ECE for the 2-channel control from its saved checkpoints, directly comparable to the external validation figures above |
| — | `segfree_fusion_comparison.py` | Trains Concat Fusion and FiLM Fusion under segmentation-free slices (corrected age, seeds 42/123), filling the main-text age-only/image-only/fusion-mechanism comparison table under the deployable protocol |
| — | `failure_case_stratification.py` | Failure-case breakdown by site/age |
| — | `explainability_analysis.py` | Grad-CAM, attention-weight, and occlusion analysis |
| — | `significance_tests.py` | Paired statistical tests across comparisons |
| — | `fig_seed_stability.py` | Boxplot of per-seed/per-fold AUC (5-seed replication) |
| — | `generate_docx.py` / `generate_paper_ieee2col.py` / `generate_icce_paper.py` / `generate_icce_paper_6page.py` / `generate_ieee_paper.py` | Paper document generation (python-docx); `generate_icce_paper_6page.py` renders the 6-page ICCE 2026 submission, `generate_icce_paper.py` the full-length version |
| — | `fig_clinical_workflow_v2.py` | Regenerates the simplified, enlarged clinical-deployment workflow figure used by `generate_icce_paper_6page.py` |

Every training script uses the identical protocol unless stated otherwise in its own docstring: AdamW (lr=3e-4, weight decay=1e-4), CosineAnnealingLR, batch size 8, 10 epochs, patient-level `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`, `WeightedRandomSampler` + class-weighted cross-entropy for imbalance.

## Fixed splits and checkpoint verification

- `brats2020/results/fixed_splits.json` — the exact patient-to-fold assignment (by row index and subject ID) for every `StratifiedKFold` seed used in this paper (42, 123, 2024, 3407, 9999). Re-running any training script with the documented seed reproduces these splits deterministically; this file lets you verify a specific reported number against the specific split it came from without re-running training.
- `brats2020/results/checkpoint_manifest.json` — a SHA-256 hash of every saved checkpoint under `brats2020/checkpoints/`, so a checkpoint's identity can be verified independent of its filename or provenance claims.
- Regenerate both with `python export_reproducibility_artifacts.py`.

## The age-imputation correction

`stage2_preprocessing.py`'s original `Age` imputation (`fillna(median)`) created an exact-value spike affecting 100% of LGG subjects (who have no real age data in `survival_info.csv` at all) versus 19.5% of HGG subjects — a missingness-based shortcut a nonlinear model can exploit as a near-perfect grade detector, independent of genuine age-grade biology. `build_metadata_age_corrected.py` documents this in full and produces a corrected metadata file using random-from-observed-distribution imputation instead. Every script accepting `--corrected-age` uses this corrected file; scripts without that flag use the original `metadata.csv` and are retained for transparency and before/after comparison, not because the original imputation is endorsed.

## Notes on exact reproducibility

Re-running a script with its documented seed reproduces the same `StratifiedKFold` split and model initialization, but GPU-level nondeterminism (cuDNN algorithm selection, non-deterministic reduction order) means the exact AUC to the fourth decimal is not guaranteed to be bit-identical across hardware or runs — documented explicitly in Section VI-B rather than silently smoothed over. Report a range of seeds, not a single run, when reproducibility at that precision matters.

## Data statement

All imaging and clinical data are drawn exclusively from the publicly released, pre-de-identified BraTS 2020 training collection. No additional patient data were collected, and no re-identification of subjects was attempted at any stage, including in the site-provenance and leave-site-out analyses, which use only the collection-provenance metadata BraTS itself distributes.
