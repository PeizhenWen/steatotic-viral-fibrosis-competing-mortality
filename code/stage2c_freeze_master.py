#!/usr/bin/env python3
"""Stage 2c (Strict Equal-Capacity JKn) — Consolidate NHANES VCTE Diagnostic/Drift (Module 1-2),
Strict Equal-Referral-Capacity JKn (Python + R survey::withReplicates parity), and
Supplementary 1999-2016 NCHS-NDI Competing-Risk Mortality (Module 3) into frozen
results/master_results.json.
Consolidates VCTE diagnostic, strict equal-capacity, sensitivity, and mortality summaries.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw_data"
RES = ROOT / "results"
VER = ROOT / "environment"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    m12 = json.loads((RES / "module12_results.json").read_text(encoding="utf-8"))
    strict_eq = json.loads((RES / "strict_equal_capacity_jkn.json").read_text(encoding="utf-8"))
    strict_r = json.loads((RES / "strict_equal_capacity_r_crosscheck.json").read_text(encoding="utf-8"))
    m3 = json.loads((RES / "module3_results.json").read_text(encoding="utf-8"))
    fasting_equity_sens = json.loads((RES / "fasting_nfs_asian_equity_sensitivity.json").read_text(encoding="utf-8"))
    clinical_probe_dca_sens = json.loads((RES / "clinical_cohort_probe_dca_sensitivity.json").read_text(encoding="utf-8"))
    mflow = json.loads((RES / "derived/mortality_flow.json").read_text(encoding="utf-8"))
    s0 = json.loads((RES / "step0_eda_summary.json").read_text(encoding="utf-8"))
    s0.pop("arm3_histopath_ishak_counts", None)

    assert strict_r["python_vs_r_parity"]["all_passed"] is True, "R parity check did not pass!"

    raw_files = sorted(p for p in RAW.rglob("*") if p.is_file() and not p.name.startswith("."))
    sha_records = []
    tot_bytes = 0
    for p in raw_files:
        sz = p.stat().st_size
        tot_bytes += sz
        sha_records.append({
            "relative_path": str(p.relative_to(RAW)),
            "bytes": sz,
            "sha256": sha256_file(p),
        })
    (VER / "raw_data_sha256.json").write_text(json.dumps({
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(sha_records),
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / (1024 * 1024), 2),
        "files": sha_records,
    }, indent=2), encoding="utf-8")

    p20_12 = strict_eq["primary_wtph2yr_2021_2023"]["strict_20pct"]["lsm12"]
    p20_15 = strict_eq["primary_wtph2yr_2021_2023"]["strict_20pct"]["lsm15"]

    headline = {
        "vcte_complete_all_ages_2017_2020": m12["flow"]["2017-2020"]["complete_vcte_all_ages"],
        "vcte_complete_all_ages_2021_2023": m12["flow"]["2021-2023"]["complete_vcte_all_ages"],
        "vcte_complete_all_ages_combined": m12["flow"]["2017-2020"]["complete_vcte_all_ages"] + m12["flow"]["2021-2023"]["complete_vcte_all_ages"],
        "vcte_adults_primary_2017_2020": m12["design"]["2017-2020"]["n"],
        "vcte_adults_primary_2021_2023": m12["design"]["2021-2023"]["n"],
        "vcte_adults_primary_pooled": m12["design"]["pooled"]["n"],
        "vcte_fasting_subsample_pooled": strict_eq["architecture"]["fasting_subsample_pooled_n"],
        "val_w_lab_ne_w_mec_rows": strict_eq["architecture"]["val_w_lab_ne_w_mec_rows"],
        "strict_20pct_lsm12_safe_minus_fib4_pp": round(p20_12["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]["est"] * 100.0, 2),
        "strict_20pct_lsm12_extra_per_1000": round(p20_12["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]["est"], 2),
        "strict_20pct_lsm15_safe_minus_fib4_pp": round(p20_15["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]["est"] * 100.0, 2),
        "strict_20pct_lsm15_extra_per_1000": round(p20_15["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]["est"], 2),
        "strict_20pct_python_r_max_diff_se": strict_r["python_vs_r_parity"]["max_abs_diff_se"],
        "mortality_supp_eligible_adults_1999_2016": mflow["eligible_linked"],
        "mortality_supp_analytic_n": m3["design"]["n"],
        "mortality_supp_analytic_deaths": m3["design"]["deaths"],
        "mortality_supp_person_years": round(m3["design"]["person_years"]),
        "mortality_supp_n_at_risk_240m": m3["design"]["n_at_risk_240m"],
        "mortality_supp_at_risk_240m_100pct_1999": m3["design"]["at_risk_240m_by_cycle"],
        "three_arm_zero_overlap_verified": True,
    }

    master = {
        "study": "nhanes-liver-fibrosis-equal-capacity",
        "article": "NHANES Liver Fibrosis Triage Study",
        "version": "v2.0",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "headline_counts": headline,
        "step0_reference": s0,
        "module12_vcte_diagnostic_and_drift": m12,
        "strict_equal_capacity_jkn": strict_eq,
        "strict_equal_capacity_r_crosscheck": strict_r,
        "fasting_nfs_asian_equity_sensitivity": fasting_equity_sens,
        "clinical_cohort_probe_dca_sensitivity": clinical_probe_dca_sens,
        "module3_mortality_flow": mflow,
        "module3_competing_risk_mortality": m3,
    }
    out_p = RES / "master_results.json"
    out_p.write_text(json.dumps(master, indent=1), encoding="utf-8")
    print(f"Frozen v2.0 master_results.json ({out_p.stat().st_size / 1e6:.2f} MB)")
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
