#!/usr/bin/env python3
"""Stage 2c — Consolidate Modules 1-4 into frozen _WORK/03_results/master_results.json
and generate _WORK/06_verification/raw_data_sha256.json + tidy table CSV exports.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
RES = ROOT / "_WORK/03_results"
VER = ROOT / "_WORK/06_verification"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    m12 = json.loads((RES / "module12_results.json").read_text(encoding="utf-8"))
    m3 = json.loads((RES / "module3_results.json").read_text(encoding="utf-8"))
    m4 = json.loads((RES / "module4_results.json").read_text(encoding="utf-8"))
    mflow = json.loads((RES / "derived/mortality_flow.json").read_text(encoding="utf-8"))
    s0 = json.loads((RES / "step0_eda_summary.json").read_text(encoding="utf-8"))

    # Compute exact SHA-256 registry for all raw files in _WORK/01_raw_data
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

    # Build top-level headline summary for rapid verification parity
    headline = {
        "vcte_complete_all_ages_2017_2020": m12["flow"]["2017-2020"]["complete_vcte_all_ages"],
        "vcte_complete_all_ages_2021_2023": m12["flow"]["2021-2023"]["complete_vcte_all_ages"],
        "vcte_complete_all_ages_combined": m12["flow"]["2017-2020"]["complete_vcte_all_ages"] + m12["flow"]["2021-2023"]["complete_vcte_all_ages"],
        "vcte_adults_primary_2017_2020": m12["design"]["2017-2020"]["n"],
        "vcte_adults_primary_2021_2023": m12["design"]["2021-2023"]["n"],
        "vcte_adults_primary_pooled": m12["design"]["pooled"]["n"],
        "vcte_fasting_subsample_pooled": m12["flow"]["2017-2020"]["fasting_subsample_primary"] + m12["flow"]["2021-2023"]["fasting_subsample_primary"],
        "mortality_eligible_adults_1999_2016": mflow["eligible_linked"],
        "mortality_eligible_deaths_1999_2016": mflow["eligible_deaths"],
        "mortality_analytic_n": m3["design"]["n"],
        "mortality_analytic_deaths": m3["design"]["deaths"],
        "mortality_person_years": round(m3["design"]["person_years"]),
        "who_countries_2000plus": m4["who"]["n_countries_any_2000plus_both_causes"],
        "who_countries_late_ge2015": m4["who"]["n_countries_late_ge2015"],
        "who_countries_paired": m4["who"]["n_countries_paired_early_and_late"],
        "histology_inserm_n": m4["ishak"]["hcc_inserm_fr_2015"]["n"],
        "histology_tcga_n": m4["ishak"]["lihc_tcga"]["n"],
        "histology_pooled_n": m4["ishak"]["pooled"]["n"],
    }

    master = {
        "topic_id": "study",
        "article": "Study",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "headline_counts": headline,
        "step0_reference": s0,
        "module12_vcte_diagnostic_and_drift": m12,
        "module3_mortality_flow": mflow,
        "module3_competing_risk_mortality": m3,
        "module4_who_and_histopathology": m4,
    }
    out_p = RES / "master_results.json"
    out_p.write_text(json.dumps(master, indent=1), encoding="utf-8")
    print(f"Frozen master_results.json ({out_p.stat().st_size / 1e6:.2f} MB) and raw_data_sha256.json ({len(sha_records)} files, {tot_bytes/1e6:.1f} MB)")
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
