# Fibrosis Scores and the Yield of Liver Elastography at a Fixed Referral Rate in US Adults

Reproducible data-preparation code, complex-survey jackknife (JKn) statistical analyses, R `survey::withReplicates` cross-verification scripts, extended clinical sensitivity analyses (Pre-VCTE EHR At-Risk & MASLD cohorts, M- vs XL-probe strict-20% audits, 1%–10% decision curve analysis, strict Baveno VII >15.0 kPa, unrecorded-alcohol bounds, original fasting-glucose NFS, symmetric NFS mortality overlap & accidental negative-control audits), figure-generation code, and frozen aggregate summary tables. All analyses rely exclusively on open-access US CDC NHANES and NCHS public-use linked mortality datasets.

## Contents

### `code/`
- `code/survey_utils.py` — Complex-survey JKn replicate-weight utilities (strata/PSU nesting, domain subsetting, weighted AUROC, weighted logistic regression)
- `code/stage1a_download_companion_xpt.py` — Automated acquisition of CDC NHANES XPT files
- `code/stage1b_build_vcte_analytic.py` — Construction of Arms 1A (2017–March 2020) and 1B (August 2021–August 2023) VCTE analytic cohorts preserving CDC triple weights (`WTMECPRP`/`WTMEC2YR`, `WTPH2YR`, `WTSAFPRP`/`WTSAF2YR`)
- `code/stage1c_build_mortality_cohort.py` — Construction of strictly non-overlapping Arm 2 (1999–2016 NCHS-NDI linked mortality cohort)
- `code/stage2a_module12_diagnostic_drift.py` — Diagnostic performance, Satterthwaite two-cycle prevalence drift, covariate standardization, external temporal calibration (CITL, slopes, O:E, Brier), NRI, and equity audit
- `code/stage2b_module3_mortality.R` — Survey-weighted Cox and Fine–Gray competing-risk mortality models, non-causal BMI+T2DM component-overlap audits (SAFE and symmetric NFS), negative-control outcomes (accidental Code 004 and cancer Code 002), 1-/2-year landmarks, and 10-/15-/20-year CIFs
- `code/stage2d_strict_equal_capacity_jkn.py` — Strict equal-referral-capacity (20.00% primary; 10.00%, 24.46%, 30.00%) replicate-internal weighted quantiles
- `code/stage2d_strict_equal_capacity_jkn.R` — Independent dual-language R `survey::withReplicates` verification across all 10 primary estimators (`max |ΔSE| = 5.6e-13`)
- `code/stage2e_fasting_nfs_asian_equity_sensitivity.py` — Restored original Angulo fasting-glucose NFS, Asian-American lean-BMI (<23/<25 kg/m2) uniform-adiposity MASLD audit, strict-20% EODs, and 23-stratum reconciliation
- `code/stage2f_clinical_cohort_probe_dca_sensitivity.py` — Pre-VCTE EHR At-Risk & MASLD cohorts, M- vs XL-probe strict-20% audits, 1%–10% JKn DCA bands, strict Baveno VII >15.0 kPa, unrecorded-alcohol bounds, and published NFS EODs
- `code/stage2c_freeze_master.py` — Master aggregate result consolidation
- `code/stage3a_generate_figures.py` & `code/tnr_nogrid_mpl.py` — Publication vector figure generation (Times New Roman, 300 DPI)

### `results/`
- `results/master_results.json`
- `results/module12_results.json`
- `results/module3_results.json`
- `results/strict_equal_capacity_jkn.json`
- `results/strict_equal_capacity_r_crosscheck.json`
- `results/fasting_nfs_asian_equity_sensitivity.json`
- `results/clinical_cohort_probe_dca_sensitivity.json`
- `results/derived/vcte_flow.json` & `results/derived/mortality_flow.json`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

```bash
python3 code/stage1a_download_companion_xpt.py
python3 code/stage1b_build_vcte_analytic.py && python3 code/stage1c_build_mortality_cohort.py
python3 code/stage2a_module12_diagnostic_drift.py && Rscript code/stage2b_module3_mortality.R
python3 code/stage2d_strict_equal_capacity_jkn.py && Rscript code/stage2d_strict_equal_capacity_jkn.R
python3 code/stage2e_fasting_nfs_asian_equity_sensitivity.py && python3 code/stage2f_clinical_cohort_probe_dca_sensitivity.py
python3 code/stage2c_freeze_master.py && python3 code/stage3a_generate_figures.py
```

## License

Released under the MIT License. See `LICENSE` for details.
