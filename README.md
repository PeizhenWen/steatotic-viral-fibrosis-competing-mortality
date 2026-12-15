# Temporal Validation of Noninvasive Liver Fibrosis Scores at Prespecified Elastography Referral Targets

Data-acquisition scripts, statistical models, figure code, and aggregate summary files accompanying the study above. All analyses use publicly accessible datasets.

## Contents

### `code/`
- `code/stage1a_download_companion_xpt.py`
- `code/stage1b_build_vcte_analytic.py`
- `code/stage1c_build_mortality_cohort.py`
- `code/stage1d_module4_who_ishak.py`
- `code/stage2a_module12_diagnostic_drift.py`
- `code/stage2b_module3_mortality.R`
- `code/stage2c_freeze_master.py`
- `code/stage3a_generate_figures.py`
- `code/survey_helpers.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/master_results.json`
- `results/module12_results.json`
- `results/module3_results.json`
- `results/module4_results.json`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
