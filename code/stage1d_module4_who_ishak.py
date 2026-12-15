#!/usr/bin/env python3
"""Stage 1d — Module 4: Cross-National WHO Mortality (ICD-10 K70/K74 Cirrhosis & C22/C22.0 HCC)
and Biopsy/Resection Histopathologic Fibrosis Triangulation (INSERM France n=243 + TCGA-LIHC n=218).

Reads downloaded official WHO Mortality Database raw files (Feb 2026 release) and cBioPortal public clinical JSONs.
Computes exact WHO World Standard (2000-2025) age-standardized death rates (ASDR per 100,000) across nations,
early (2000-2004) vs late (latest 5 years >=2015) trajectory shifts, USA annual series (2000-latest),
cross-national Spearman cirrhosis-vs-liver cancer correlation, and etiology-stratified non-cirrhotic HCC proportions.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "_WORK/01_raw_data/validation"
WHO_DIR = VAL / "who_mortality"
CBIO_DIR = VAL / "cbioportal_clinical"
RES = ROOT / "_WORK/03_results"
TAB = ROOT / "_WORK/05_tables"
TAB.mkdir(parents=True, exist_ok=True)

# Ahmad et al. (2001) WHO World Standard Population (2000-2025) for 18 five-year bands (0-4, 5-9, ..., 80-84, 85+)
WHO_STD_18 = np.array([
    8.86, 8.69, 8.60, 8.47, 8.22, 7.93, 7.61, 7.15, 6.59,
    6.04, 5.37, 4.55, 3.72, 2.96, 2.21, 1.52, 0.91, 0.63
], dtype=float)
WHO_STD_18 = WHO_STD_18 / WHO_STD_18.sum()

# 16-band collapsed at 75+ for Frmat 03/04
WHO_STD_16 = np.concatenate([WHO_STD_18[:15], [WHO_STD_18[15:].sum()]])


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def parse_num(s: str) -> float:
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def extract_18_bands(row: list[str], start_idx: int, frmat: str) -> tuple[np.ndarray | None, int]:
    """Map WHO Deaths2..Deaths25 or Pop2..Pop25 into 18 (0-4..85+) or 16 (0-4..75+) age bands.
    Row positions relative to Deaths1/Pop1 (start_idx):
      +1 = age 0 (Deaths2)
      +2..+5 = ages 1..4 (Deaths3..6; in Frmat 01/02 Deaths3 = 1-4 and 4..6 blank)
      +6..+21 = 5-yr bands 5-9 .. 80-84 (Deaths7..22)
      +22..+24 = 85-89, 90-94, 95+ (Deaths23..25; in Frmat 01/02 Deaths23 = 85+)
    """
    fm = frmat.strip().zfill(2)
    if fm in ("00", "01", "02"):
        vals = [parse_num(row[start_idx + i]) for i in range(1, 25)]
        b0 = sum(vals[0:5])       # 0-4
        mid = vals[5:21]          # 5-9 through 80-84 (16 bands)
        b85 = sum(vals[21:24])    # 85+
        return np.array([b0] + mid + [b85], dtype=float), 18
    if fm in ("03", "04"):
        vals = [parse_num(row[start_idx + i]) for i in range(1, 25)]
        b0 = sum(vals[0:5])       # 0-4
        mid = vals[5:19]          # 5-9 through 70-74 (14 bands)
        b75 = sum(vals[19:24])    # 75+
        return np.array([b0] + mid + [b75], dtype=float), 16
    return None, 0


def run_who() -> tuple[dict, list[dict]]:
    prov = []
    cc_path = WHO_DIR / "country_codes"
    country_names = {}
    with cc_path.open("r", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for row in r:
            country_names[row["country"].strip()] = row["name"].strip()

    # Load national-level population (Admin1 == "" and SubDiv == "", Year >= 2000, Sex in {1, 2})
    pop_path = WHO_DIR / "pop"
    pop_map: dict[tuple[str, int], tuple[np.ndarray, int]] = {}
    pop_skipped = 0
    pop_rows = 0
    with pop_path.open("r", encoding="utf-8", errors="ignore") as f:
        hdr = next(csv.reader(f))
        idx_c, idx_a1, idx_sd, idx_y, idx_sex, idx_fm, idx_p1 = (
            hdr.index("Country"), hdr.index("Admin1"), hdr.index("SubDiv"),
            hdr.index("Year"), hdr.index("Sex"), hdr.index("Frmat"), hdr.index("Pop1")
        )
        for row in csv.reader(f):
            pop_rows += 1
            if row[idx_a1].strip() or row[idx_sd].strip():
                continue
            yr = int(row[idx_y])
            if yr < 2000:
                continue
            if row[idx_sex].strip() not in ("1", "2"):
                continue
            bands, nb = extract_18_bands(row, idx_p1, row[idx_fm])
            if bands is None or bands.sum() <= 0:
                pop_skipped += 1
                continue
            key = (row[idx_c].strip(), yr)
            if key not in pop_map:
                pop_map[key] = (bands.copy(), nb)
            else:
                prev_b, prev_nb = pop_map[key]
                if prev_nb == nb:
                    pop_map[key] = (prev_b + bands, nb)
                else:
                    # Collapse both to 16 bands if mixed
                    b16_a = prev_b if prev_nb == 16 else np.concatenate([prev_b[:15], [prev_b[15:].sum()]])
                    b16_b = bands if nb == 16 else np.concatenate([bands[:15], [bands[15:].sum()]])
                    pop_map[key] = (b16_a + b16_b, 16)
    prov.append({"file": str(pop_path.relative_to(ROOT / "_WORK/01_raw_data")), "bytes": pop_path.stat().st_size,
                 "sha256": sha256_file(pop_path), "rows": pop_rows})

    # Load UN WPP 2024 Medium 5-yr age-group population as official fallback when WHO pop lacks recent years (e.g. USA 2008-2023)
    wpp_path = WHO_DIR / "un_wpp2024" / "WPP2024_PopulationByAge5GroupSex_Medium.csv.gz"
    wpp_map: dict[tuple[str, int], np.ndarray] = {}
    if wpp_path.exists():
        def norm_name(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

        aliases = {
            "czech republic": "czechia",
            "turkey": "turkiye",
            "t rkiye": "turkiye",
            "hong kong sar": "china hong kong sar",
            "macau sar": "china macao sar",
            "bolivia": "bolivia plurinational state of",
            "venezuela": "venezuela bolivarian republic of",
            "macedonia former yugoslav republic of": "north macedonia",
            "the former yugoslav republic of macedonia": "north macedonia",
            "virgin islands usa": "united states virgin islands",
            "st vincent and grenadines": "saint vincent and the grenadines",
            "saint vincent and grenadines": "saint vincent and the grenadines",
            "st lucia": "saint lucia",
            "st kitts and nevis": "saint kitts and nevis",
            "occupied palestinian territory": "state of palestine",
            "korea republic of": "republic of korea",
            "moldova republic of": "republic of moldova",
            "reunion": "r union",
            "curacao": "cura ao",
        }
        # Map normalized WPP name -> unique WHO country codes. Self-aliases are omitted so a
        # national population is not added twice.
        who_norm_to_codes: dict[str, list[str]] = collections.defaultdict(list)

        def add_code(key: str, code: str) -> None:
            if code not in who_norm_to_codes[key]:
                who_norm_to_codes[key].append(code)

        for code, nm in country_names.items():
            nn = norm_name(nm)
            add_code(nn, code)
            alias = aliases.get(nn)
            if alias and alias != nn:
                add_code(alias, code)

        age_to_idx = {
            "0-4": 0, "5-9": 1, "10-14": 2, "15-19": 3, "20-24": 4, "25-29": 5,
            "30-34": 6, "35-39": 7, "40-44": 8, "45-49": 9, "50-54": 10, "55-59": 11,
            "60-64": 12, "65-69": 13, "70-74": 14, "75-79": 15, "80-84": 16,
            "85-89": 17, "90-94": 17, "95-99": 17, "100+": 17,
        }
        wpp_rows = 0
        with gzip.open(wpp_path, "rt", encoding="utf-8", errors="ignore") as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_lt = hdr.index("LocTypeName")
            i_loc = hdr.index("Location")
            i_yr = hdr.index("Time")
            i_ag = hdr.index("AgeGrp")
            i_pt = hdr.index("PopTotal")
            for row in rdr:
                wpp_rows += 1
                if row[i_lt] != "Country/Area":
                    continue
                yr = int(row[i_yr])
                if yr < 2000 or yr > 2025:
                    continue
                ag = row[i_ag]
                if ag not in age_to_idx:
                    continue
                loc_n = norm_name(row[i_loc])
                codes = who_norm_to_codes.get(loc_n)
                if not codes:
                    continue
                pop_val = parse_num(row[i_pt]) * 1000.0
                bi = age_to_idx[ag]
                for code in codes:
                    k = (code, yr)
                    if k not in wpp_map:
                        wpp_map[k] = np.zeros(18, dtype=float)
                    wpp_map[k][bi] += pop_val
        # Fill missing WHO pop entries from UN WPP 2024
        wpp_filled = 0
        for k, arr in wpp_map.items():
            if k not in pop_map and arr.sum() > 0:
                pop_map[k] = (arr, 18)
                wpp_filled += 1
        prov.append({"file": str(wpp_path.relative_to(ROOT / "_WORK/01_raw_data")), "bytes": wpp_path.stat().st_size,
                     "sha256": sha256_file(wpp_path), "rows": wpp_rows, "country_years_filled": wpp_filled})

    # Stream Morticd10_part1..6 for Year >= 2000, national totals, Lists 103 & 104 (exact ICD-10 3- or 4-char)
    # Accumulate deaths by (country, year, cause_group) using Sex 1+2 summed
    deaths_acc: dict[tuple[str, int, str], tuple[np.ndarray, int]] = {}
    deaths_tot_counts: dict[tuple[str, int, str], float] = collections.defaultdict(float)
    lists_seen: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    codes_seen_cy: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    mort_skipped_frmat = 0
    mort_rows_scanned = 0

    for part_i in range(1, 7):
        mp = WHO_DIR / f"Morticd10_part{part_i}"
        if not mp.exists():
            continue
        p_rows = 0
        with mp.open("r", encoding="utf-8", errors="ignore") as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            ic, ia1, isd, iy, il, ica, isx, ifm, id1 = (
                hdr.index("Country"), hdr.index("Admin1"), hdr.index("SubDiv"),
                hdr.index("Year"), hdr.index("List"), hdr.index("Cause"),
                hdr.index("Sex"), hdr.index("Frmat"), hdr.index("Deaths1")
            )
            for row in rdr:
                p_rows += 1
                mort_rows_scanned += 1
                if row[ia1].strip() or row[isd].strip():
                    continue
                lst = row[il].strip()
                if lst not in ("103", "104"):
                    continue
                yr = int(row[iy])
                if yr < 2000:
                    continue
                if row[isx].strip() not in ("1", "2"):
                    continue
                cause = row[ica].strip().upper()
                # Fast filter before parsing numbers
                c_groups = []
                if cause.startswith("K70") or cause.startswith("K74"):
                    c_groups.append("cirrhosis")
                    if cause.startswith("K70"):
                        c_groups.append("ald_cirrhosis")
                    if cause.startswith("K74"):
                        c_groups.append("non_ald_cirrhosis")
                elif cause.startswith("C22"):
                    c_groups.append("liver_cancer")
                    if cause == "C220":
                        c_groups.append("hcc_c220")
                elif cause == "AAA":
                    c_groups.append("all_cause")
                else:
                    continue

                ctry = row[ic].strip()
                lists_seen[(ctry, yr)].add(lst)
                codes_seen_cy[(ctry, yr)].add(cause)
                bands, nb = extract_18_bands(row, id1, row[ifm])
                if bands is None:
                    mort_skipped_frmat += 1
                    continue
                d1_val = parse_num(row[id1])
                for cg in c_groups:
                    k = (ctry, yr, cg)
                    deaths_tot_counts[k] += d1_val
                    if k not in deaths_acc:
                        deaths_acc[k] = (bands.copy(), nb)
                    else:
                        pb, pnb = deaths_acc[k]
                        if pnb == nb:
                            deaths_acc[k] = (pb + bands, nb)
                        else:
                            b16_a = pb if pnb == 16 else np.concatenate([pb[:15], [pb[15:].sum()]])
                            b16_b = bands if nb == 16 else np.concatenate([bands[:15], [bands[15:].sum()]])
                            deaths_acc[k] = (b16_a + b16_b, 16)
        prov.append({"file": str(mp.relative_to(ROOT / "_WORK/01_raw_data")), "bytes": mp.stat().st_size,
                     "sha256": sha256_file(mp), "rows": p_rows})

    # Compute ASDR per 100,000 for every country-year with matching population
    asdr_rows = []
    cy_asdr: dict[tuple[str, int], dict[str, float]] = collections.defaultdict(dict)
    valid_cy_keys = sorted(set((c, y) for (c, y, _) in deaths_acc.keys()))
    no_pop_cy = 0
    for ctry, yr in valid_cy_keys:
        if (ctry, yr) not in pop_map:
            no_pop_cy += 1
            continue
        p_bands, p_nb = pop_map[(ctry, yr)]
        for cg in ("cirrhosis", "ald_cirrhosis", "non_ald_cirrhosis", "liver_cancer", "hcc_c220", "all_cause"):
            if (ctry, yr, cg) not in deaths_acc:
                continue
            d_bands, d_nb = deaths_acc[(ctry, yr, cg)]
            # Align 18 vs 16 bands
            if p_nb == 18 and d_nb == 18:
                pb, db, std_w = p_bands, d_bands, WHO_STD_18
            else:
                pb = p_bands if p_nb == 16 else np.concatenate([p_bands[:15], [p_bands[15:].sum()]])
                db = d_bands if d_nb == 16 else np.concatenate([d_bands[:15], [d_bands[15:].sum()]])
                std_w = WHO_STD_16
            # Avoid divide-by-zero in empty population bands
            if np.any(pb <= 0):
                # Require positive population in all adult bands (bands >= 4, age 20+)
                if np.any(pb[4:] <= 0):
                    continue
                rates = np.where(pb > 0, db / pb * 100000.0, 0.0)
            else:
                rates = db / pb * 100000.0
            asdr = float(np.sum(rates * std_w))
            cy_asdr[(ctry, yr)][cg] = asdr
            asdr_rows.append({
                "country": ctry, "name": country_names.get(ctry, ctry), "year": yr,
                "cause": cg, "asdr": asdr, "deaths": deaths_tot_counts[(ctry, yr, cg)],
                "has_4char": ("104" in lists_seen[(ctry, yr)])
            })

    def is_uk_constituent(code: str) -> bool:
        """England and Wales, Scotland, and Northern Ireland overlap the UK aggregate."""
        nm = re.sub(r"[^a-z0-9]+", " ", country_names.get(code, "").lower()).strip()
        return nm.startswith("united kingdom ")

    # Identify countries with BOTH cirrhosis and liver_cancer in 2000+.
    # Drop UK constituent regions when they would be double-counted against the UK total.
    countries_both_2000plus = sorted({
        c for (c, y), d in cy_asdr.items()
        if "cirrhosis" in d and "liver_cancer" in d and not is_uk_constituent(c)
    })

    # Build early (2000-2004 mean) vs late (latest up to 5 available years, latest >= 2015) per country
    by_ctry_years = collections.defaultdict(list)
    for (c, y), d in cy_asdr.items():
        if "cirrhosis" in d and "liver_cancer" in d:
            by_ctry_years[c].append(y)

    country_windows = []
    tidy_window_rows = []
    for c in countries_both_2000plus:
        yrs = sorted(by_ctry_years[c])
        early_yrs = [y for y in yrs if 2000 <= y <= 2004]
        late_cand = [y for y in yrs if y >= 2015]
        if not early_yrs or not late_cand:
            continue
        late_yrs = late_cand[-5:]
        e_cir = float(np.mean([cy_asdr[(c, y)]["cirrhosis"] for y in early_yrs]))
        l_cir = float(np.mean([cy_asdr[(c, y)]["cirrhosis"] for y in late_yrs]))
        e_lc = float(np.mean([cy_asdr[(c, y)]["liver_cancer"] for y in early_yrs]))
        l_lc = float(np.mean([cy_asdr[(c, y)]["liver_cancer"] for y in late_yrs]))
        if e_cir <= 0 or e_lc <= 0:
            continue
        pct_cir = (l_cir - e_cir) / e_cir * 100.0
        pct_lc = (l_lc - e_lc) / e_lc * 100.0
        # Also ALD share of cirrhosis in late window if available
        l_ald_vals = [cy_asdr[(c, y)].get("ald_cirrhosis", np.nan) for y in late_yrs]
        l_ald = float(np.nanmean(l_ald_vals)) if np.any(np.isfinite(l_ald_vals)) else None
        nm = country_names.get(c, c)
        country_windows.append({
            "country": c, "name": nm,
            "early_years": f"{early_yrs[0]}-{early_yrs[-1]}", "n_early_yrs": len(early_yrs),
            "late_years": f"{late_yrs[0]}-{late_yrs[-1]}", "n_late_yrs": len(late_yrs),
            "cirrhosis_early": e_cir, "cirrhosis_late": l_cir, "cirrhosis_pct_change": pct_cir,
            "liver_cancer_early": e_lc, "liver_cancer_late": l_lc, "liver_cancer_pct_change": pct_lc,
            "ald_cirrhosis_late": l_ald,
        })
        for win, cv, lv in [("early_2000_2004", e_cir, e_lc), ("late_recent_ge2015", l_cir, l_lc)]:
            tidy_window_rows.append({"country": c, "name": nm, "window": win, "cause": "cirrhosis_K70_K74", "asdr": cv})
            tidy_window_rows.append({"country": c, "name": nm, "window": win, "cause": "liver_cancer_C22", "asdr": lv})

    # Write module4_who_country_asdr.csv
    pd.DataFrame(tidy_window_rows).to_csv(TAB / "module4_who_country_asdr.csv", index=False)

    # Summary stats across paired countries
    cir_chg = np.array([r["cirrhosis_pct_change"] for r in country_windows])
    lc_chg = np.array([r["liver_cancer_pct_change"] for r in country_windows])
    cir_late = np.array([r["cirrhosis_late"] for r in country_windows])
    lc_late = np.array([r["liver_cancer_late"] for r in country_windows])
    rho_late, p_late = stats.spearmanr(cir_late, lc_late)
    rho_chg, p_chg = stats.spearmanr(cir_chg, lc_chg)

    # Also compute late-window correlation across ALL countries with >=2015 data (even if missing 2000-2004)
    all_late_rows = []
    for c in countries_both_2000plus:
        yrs = sorted(y for y in by_ctry_years[c] if y >= 2015)
        if not yrs:
            continue
        ly = yrs[-5:]
        all_late_rows.append({
            "country": c, "name": country_names.get(c, c),
            "late_years": f"{ly[0]}-{ly[-1]}",
            "cirrhosis_late": float(np.mean([cy_asdr[(c, y)]["cirrhosis"] for y in ly])),
            "liver_cancer_late": float(np.mean([cy_asdr[(c, y)]["liver_cancer"] for y in ly])),
        })
    rho_all_late, p_all_late = stats.spearmanr(
        [r["cirrhosis_late"] for r in all_late_rows],
        [r["liver_cancer_late"] for r in all_late_rows],
    )

    # HCC (C220) share of C22 deaths where 4-char coding is present (latest 5 yrs >=2015 per country)
    hcc_num, c22_den, n_hcc_ctry = 0.0, 0.0, 0
    for c in countries_both_2000plus:
        yrs4 = sorted(y for y in by_ctry_years[c] if y >= 2015 and "hcc_c220" in cy_asdr[(c, y)])
        if not yrs4:
            continue
        n_hcc_ctry += 1
        for y in yrs4[-5:]:
            hcc_num += deaths_tot_counts[(c, y, "hcc_c220")]
            c22_den += deaths_tot_counts[(c, y, "liver_cancer")]

    # USA (2450) annual series 2000-latest
    usa_series = []
    usa_yrs = sorted(y for (c, y) in cy_asdr if c == "2450")
    for y in usa_yrs:
        d = cy_asdr[("2450", y)]
        usa_series.append({
            "year": y,
            "cirrhosis_asdr": d.get("cirrhosis"),
            "ald_cirrhosis_asdr": d.get("ald_cirrhosis"),
            "non_ald_cirrhosis_asdr": d.get("non_ald_cirrhosis"),
            "liver_cancer_asdr": d.get("liver_cancer"),
            "hcc_c220_asdr": d.get("hcc_c220"),
            "cirrhosis_deaths": deaths_tot_counts.get(("2450", y, "cirrhosis")),
            "ald_cirrhosis_deaths": deaths_tot_counts.get(("2450", y, "ald_cirrhosis")),
            "liver_cancer_deaths": deaths_tot_counts.get(("2450", y, "liver_cancer")),
            "hcc_c220_deaths": deaths_tot_counts.get(("2450", y, "hcc_c220")),
        })
    pd.DataFrame(usa_series).to_csv(TAB / "module4_who_usa_series.csv", index=False)

    # USA pre-pandemic (2017-2019) vs pandemic/post (2020-latest) comparison
    usa_pre = [r for r in usa_series if 2017 <= r["year"] <= 2019]
    usa_post = [r for r in usa_series if r["year"] >= 2020]
    usa_summary = {
        "years_covered": f"{usa_yrs[0]}-{usa_yrs[-1]}" if usa_yrs else None,
        "n_years": len(usa_yrs),
        "first_year": usa_series[0] if usa_series else None,
        "latest_year": usa_series[-1] if usa_series else None,
        "cirrhosis_2017_2019_mean_asdr": float(np.mean([r["cirrhosis_asdr"] for r in usa_pre])) if usa_pre else None,
        "cirrhosis_2020_latest_mean_asdr": float(np.mean([r["cirrhosis_asdr"] for r in usa_post])) if usa_post else None,
        "ald_2017_2019_mean_asdr": float(np.mean([r["ald_cirrhosis_asdr"] for r in usa_pre])) if usa_pre else None,
        "ald_2020_latest_mean_asdr": float(np.mean([r["ald_cirrhosis_asdr"] for r in usa_post])) if usa_post else None,
        "liver_cancer_2017_2019_mean_asdr": float(np.mean([r["liver_cancer_asdr"] for r in usa_pre])) if usa_pre else None,
        "liver_cancer_2020_latest_mean_asdr": float(np.mean([r["liver_cancer_asdr"] for r in usa_post])) if usa_post else None,
        "hcc_2017_2019_mean_asdr": float(np.mean([r["hcc_c220_asdr"] for r in usa_pre if r["hcc_c220_asdr"] is not None])) if usa_pre else None,
        "hcc_2020_latest_mean_asdr": float(np.mean([r["hcc_c220_asdr"] for r in usa_post if r["hcc_c220_asdr"] is not None])) if usa_post else None,
        "series": usa_series,
    }

    who_res = {
        "n_countries_any_2000plus_both_causes": len(countries_both_2000plus),
        "n_countries_late_ge2015": len(all_late_rows),
        "n_countries_paired_early_and_late": len(country_windows),
        "mort_rows_scanned": mort_rows_scanned,
        "mort_rows_excluded_unmappable_frmat": mort_skipped_frmat,
        "country_years_excluded_missing_pop": no_pop_cy,
        "paired_summary": {
            "cirrhosis_pct_change_median": float(np.median(cir_chg)),
            "cirrhosis_pct_change_iqr": [float(np.percentile(cir_chg, 25)), float(np.percentile(cir_chg, 75))],
            "cirrhosis_n_increasing": int((cir_chg > 0).sum()),
            "cirrhosis_n_decreasing": int((cir_chg <= 0).sum()),
            "liver_cancer_pct_change_median": float(np.median(lc_chg)),
            "liver_cancer_pct_change_iqr": [float(np.percentile(lc_chg, 25)), float(np.percentile(lc_chg, 75))],
            "liver_cancer_n_increasing": int((lc_chg > 0).sum()),
            "liver_cancer_n_decreasing": int((lc_chg <= 0).sum()),
            "spearman_late_cirrhosis_vs_liver_cancer": {"rho": float(rho_late), "p": float(p_late), "n": len(country_windows)},
            "spearman_pct_change_cirrhosis_vs_liver_cancer": {"rho": float(rho_chg), "p": float(p_chg), "n": len(country_windows)},
        },
        "all_late_countries_spearman": {"rho": float(rho_all_late), "p": float(p_all_late), "n": len(all_late_rows)},
        "hcc_c220_share_of_c22": {
            "n_countries_with_c220_ge2015": n_hcc_ctry,
            "hcc_deaths": hcc_num,
            "c22_deaths": c22_den,
            "hcc_share_pct": (hcc_num / c22_den * 100.0) if c22_den > 0 else None,
        },
        "usa": usa_summary,
        "paired_countries": country_windows,
        "all_late_countries": all_late_rows,
    }
    return who_res, prov


def map_inserm_etiology(raw: str | None) -> str:
    if not raw or raw in ("W/O Etiology", "OTHER", "HM"):
        return "Other/None"
    s = raw.strip()
    has_hbv = "HBV" in s
    has_hcv = "HCV" in s
    has_al = "Al" in s
    has_met = "METAB" in s
    if has_hbv and has_hcv:
        return "Viral (HBV/HCV)"
    if has_hbv:
        return "HBV"
    if has_hcv:
        return "HCV"
    if has_met and has_al:
        return "Metabolic + Alcohol"
    if has_met:
        return "Metabolic"
    if has_al:
        return "Alcohol"
    return "Other/None"


def mentions_alcohol(text: str) -> bool:
    """True only for a positive alcohol exposure. 'Non-alcoholic' must not match."""
    t = text.lower().replace("non-alcoholic", " ").replace("nonalcoholic", " ").replace("non alcoholic", " ")
    return "alcohol" in t


def map_tcga_etiology(raw: str | None) -> str:
    if not raw or raw in ("No History of Primary Risk Factors", "Other", "Hemochromatosis", "Alpha-1 Antitrypsin Deficiency|Other"):
        return "Other/None"
    s = raw.lower()
    has_hbv = "hepatitis b" in s
    has_hcv = "hepatitis c" in s
    has_al = mentions_alcohol(s)
    has_met = ("fatty liver" in s) or ("non-alcoholic" in s) or ("nonalcoholic" in s)
    if has_hbv and has_hcv:
        return "Viral (HBV/HCV)"
    if has_hbv:
        return "HBV"
    if has_hcv:
        return "HCV"
    if has_met and has_al:
        return "Metabolic + Alcohol"
    if has_met:
        return "Metabolic"
    if has_al:
        return "Alcohol"
    return "Other/None"


def collapse_et5(et: str) -> str:
    if et in ("HBV", "HCV", "Viral (HBV/HCV)"):
        return "Viral (HBV/HCV)"
    if et in ("Metabolic", "Metabolic + Alcohol"):
        return "Metabolic / MetALD"
    return et


def run_ishak() -> tuple[dict, list[dict]]:
    prov = []
    cohorts = {}
    pooled_rows = []
    raw_et_mappings = {"hcc_inserm_fr_2015": {}, "lihc_tcga": {}}

    for st in ("hcc_inserm_fr_2015", "lihc_tcga"):
        pp = CBIO_DIR / f"{st}_PATIENT_clinical.json"
        sp = CBIO_DIR / f"{st}_SAMPLE_clinical.json"
        p_raw = json.loads(pp.read_text(encoding="utf-8"))
        s_raw = json.loads(sp.read_text(encoding="utf-8"))
        prov.append({"file": str(pp.relative_to(ROOT / "_WORK/01_raw_data")), "bytes": pp.stat().st_size,
                     "sha256": sha256_file(pp), "rows": len(p_raw)})
        by_p = collections.defaultdict(dict)
        for r in p_raw:
            by_p[r["patientId"]][r["clinicalAttributeId"]] = r["value"]
        for r in s_raw:
            pid = r["patientId"]
            if r["clinicalAttributeId"] not in by_p[pid]:
                by_p[pid][r["clinicalAttributeId"]] = r["value"]

        recs = []
        for pid, d in by_p.items():
            fib_raw = d.get("ISHAK_FIBROSIS_SCORE")
            if not fib_raw:
                continue
            if st == "hcc_inserm_fr_2015":
                # Native METAVIR grouped F0_F1, F2_F3, F4
                cirr = (fib_raw == "F4")
                minimal = (fib_raw == "F0_F1")
                stage_std = {"F0_F1": "None/Minimal (F0-F1 / Ishak 0-2)",
                             "F2_F3": "Moderate/Bridging (F2-F3 / Ishak 3-4)",
                             "F4": "Cirrhosis (F4 / Ishak 5-6)"}[fib_raw]
                et_raw = d.get("ETIOLOGY")
                et_fine = map_inserm_etiology(et_raw)
                raw_et_mappings[st][str(et_raw)] = et_fine
                stage_tumor = d.get("BCLC_STAGE")
                vasc = d.get("VASCULAR_INVASION")
                tsize = float(d["TUMOR_SIZE"]) if d.get("TUMOR_SIZE") else np.nan
            else:
                cirr = fib_raw.startswith("5 ") or fib_raw.startswith("6 ")
                minimal = fib_raw.startswith("0 ") or fib_raw.startswith("1,2 ")
                if minimal:
                    stage_std = "None/Minimal (F0-F1 / Ishak 0-2)"
                elif cirr:
                    stage_std = "Cirrhosis (F4 / Ishak 5-6)"
                else:
                    stage_std = "Moderate/Bridging (F2-F3 / Ishak 3-4)"
                et_raw = d.get("HISTORY_HEPATO_CARCINOMA_RISK_FACTORS")
                et_fine = map_tcga_etiology(et_raw)
                raw_et_mappings[st][str(et_raw)] = et_fine
                stage_tumor = d.get("AJCC_PATHOLOGIC_TUMOR_STAGE")
                vasc = d.get("VASCULAR_INVASION")
                tsize = np.nan

            age = float(d["AGE"]) if d.get("AGE") and str(d["AGE"]).replace(".", "").isdigit() else np.nan
            sex = d.get("SEX", "")
            rec = {
                "cohort": st, "patient_id": pid, "fibrosis_raw": fib_raw, "stage_harmonized": stage_std,
                "cirrhosis": bool(cirr), "non_cirrhotic": not bool(cirr), "minimal_fibrosis": bool(minimal),
                "etiology_raw": et_raw, "etiology_fine": et_fine, "etiology_group": collapse_et5(et_fine),
                "age": age, "male": (str(sex).lower() == "male"), "tumor_stage": stage_tumor,
                "vascular_invasion": vasc, "tumor_size_mm": tsize,
            }
            recs.append(rec)
            pooled_rows.append(rec)
        cohorts[st] = pd.DataFrame(recs)

    cohorts["pooled"] = pd.DataFrame(pooled_rows)

    def summarize_df(df: pd.DataFrame, name: str) -> dict:
        n = len(df)
        n_cirr = int(df["cirrhosis"].sum())
        n_noncirr = int(df["non_cirrhotic"].sum())
        n_min = int(df["minimal_fibrosis"].sum())
        nc_p, nc_lo, nc_hi = wilson_ci(n_noncirr, n)
        mn_p, mn_lo, mn_hi = wilson_ci(n_min, n)

        raw_dist = {k: {"n": int(v), "pct": float(v / n * 100.0)} for k, v in df["fibrosis_raw"].value_counts().items()}
        harm_dist = {k: {"n": int(v), "pct": float(v / n * 100.0)} for k, v in df["stage_harmonized"].value_counts().items()}

        # By 4-group etiology (Viral, Alcohol, Metabolic/MetALD, Other/None) & fine etiology
        by_et = {}
        ct_rows = []
        for et_g in ["Metabolic / MetALD", "Alcohol", "Viral (HBV/HCV)", "Other/None"]:
            sub = df[df["etiology_group"] == et_g]
            m = len(sub)
            nc = int(sub["non_cirrhotic"].sum())
            mn = int(sub["minimal_fibrosis"].sum())
            ci_nc = wilson_ci(nc, m)
            ci_mn = wilson_ci(mn, m)
            by_et[et_g] = {
                "n": m, "cirrhosis_n": m - nc, "non_cirrhotic_n": nc,
                "non_cirrhotic_pct": ci_nc[0] * 100.0, "non_cirrhotic_ci_lo": ci_nc[1] * 100.0, "non_cirrhotic_ci_hi": ci_nc[2] * 100.0,
                "minimal_fibrosis_n": mn, "minimal_fibrosis_pct": ci_mn[0] * 100.0,
                "minimal_fibrosis_ci_lo": ci_mn[1] * 100.0, "minimal_fibrosis_ci_hi": ci_mn[2] * 100.0,
            }
            if m > 0:
                ct_rows.append([m - nc, nc])
        chi2_p = float(stats.chi2_contingency(ct_rows)[1]) if len(ct_rows) >= 2 else None

        by_et_fine = {}
        for et_f, sub in df.groupby("etiology_fine"):
            m = len(sub)
            nc = int(sub["non_cirrhotic"].sum())
            mn = int(sub["minimal_fibrosis"].sum())
            ci_nc = wilson_ci(nc, m)
            ci_mn = wilson_ci(mn, m)
            by_et_fine[et_f] = {
                "n": m, "cirrhosis_n": m - nc, "non_cirrhotic_n": nc,
                "non_cirrhotic_pct": ci_nc[0] * 100.0, "non_cirrhotic_ci_lo": ci_nc[1] * 100.0, "non_cirrhotic_ci_hi": ci_nc[2] * 100.0,
                "minimal_fibrosis_n": mn, "minimal_fibrosis_pct": ci_mn[0] * 100.0,
            }

        # Direct Fisher test: Metabolic/MetALD vs Viral and Alcohol
        sub_m = df[df["etiology_group"] == "Metabolic / MetALD"]
        sub_v = df[df["etiology_group"] == "Viral (HBV/HCV)"]
        sub_a = df[df["etiology_group"] == "Alcohol"]
        p_met_vs_viral = float(stats.fisher_exact([[int(sub_m["non_cirrhotic"].sum()), int(sub_m["cirrhosis"].sum())],
                                                   [int(sub_v["non_cirrhotic"].sum()), int(sub_v["cirrhosis"].sum())]])[1]) if len(sub_m) and len(sub_v) else None
        p_met_vs_alc = float(stats.fisher_exact([[int(sub_m["non_cirrhotic"].sum()), int(sub_m["cirrhosis"].sum())],
                                                 [int(sub_a["non_cirrhotic"].sum()), int(sub_a["cirrhosis"].sum())]])[1]) if len(sub_m) and len(sub_a) else None

        # Age & sex by cirrhosis vs non-cirrhotic
        c_age = df.loc[df["cirrhosis"], "age"].dropna()
        nc_age = df.loc[df["non_cirrhotic"], "age"].dropna()
        p_age = float(stats.mannwhitneyu(c_age, nc_age, alternative="two-sided")[1]) if len(c_age) and len(nc_age) else None
        tab_sex = [[int((df["cirrhosis"] & df["male"]).sum()), int((df["cirrhosis"] & ~df["male"]).sum())],
                   [int((df["non_cirrhotic"] & df["male"]).sum()), int((df["non_cirrhotic"] & ~df["male"]).sum())]]
        p_sex = float(stats.fisher_exact(tab_sex)[1])

        # Tumor size (INSERM only)
        ts_info = None
        if df["tumor_size_mm"].notna().sum() >= 20:
            tc = df.loc[df["cirrhosis"], "tumor_size_mm"].dropna()
            tnc = df.loc[df["non_cirrhotic"], "tumor_size_mm"].dropna()
            ts_info = {
                "cirrhosis_median_iqr_mm": [float(np.percentile(tc, 25)), float(np.median(tc)), float(np.percentile(tc, 75))],
                "non_cirrhotic_median_iqr_mm": [float(np.percentile(tnc, 25)), float(np.median(tnc)), float(np.percentile(tnc, 75))],
                "p_mann_whitney": float(stats.mannwhitneyu(tc, tnc, alternative="two-sided")[1]),
            }

        return {
            "n": n, "cirrhosis_n": n_cirr, "cirrhosis_pct": n_cirr / n * 100.0,
            "non_cirrhotic_n": n_noncirr, "non_cirrhotic_pct": nc_p * 100.0,
            "non_cirrhotic_ci_lo": nc_lo * 100.0, "non_cirrhotic_ci_hi": nc_hi * 100.0,
            "minimal_fibrosis_n": n_min, "minimal_fibrosis_pct": mn_p * 100.0,
            "minimal_fibrosis_ci_lo": mn_lo * 100.0, "minimal_fibrosis_ci_hi": mn_hi * 100.0,
            "raw_fibrosis_distribution": raw_dist,
            "harmonized_fibrosis_distribution": harm_dist,
            "by_etiology_group": by_et,
            "by_etiology_fine": by_et_fine,
            "chi2_p_across_etiology_groups": chi2_p,
            "fisher_p_metabolic_vs_viral": p_met_vs_viral,
            "fisher_p_metabolic_vs_alcohol": p_met_vs_alc,
            "age_cirrhosis_median_iqr": [float(np.percentile(c_age, 25)), float(np.median(c_age)), float(np.percentile(c_age, 75))],
            "age_non_cirrhotic_median_iqr": [float(np.percentile(nc_age, 25)), float(np.median(nc_age)), float(np.percentile(nc_age, 75))],
            "age_p_mann_whitney": p_age,
            "male_pct_cirrhosis": float(df.loc[df["cirrhosis"], "male"].mean() * 100.0),
            "male_pct_non_cirrhotic": float(df.loc[df["non_cirrhotic"], "male"].mean() * 100.0),
            "sex_p_fisher": p_sex,
            "tumor_size_mm": ts_info,
        }

    ishak_res = {
        "staging_note": "hcc_inserm_fr_2015 reports METAVIR-grouped background liver fibrosis (F0_F1, F2_F3, F4) under cBioPortal attribute ISHAK_FIBROSIS_SCORE; lihc_tcga reports Ishak 0-6 (0, 1-2, 3-4, 5, 6). Harmonized endpoints: cirrhosis (F4 / Ishak 5-6) vs non-cirrhotic (F0-F3 / Ishak 0-4) and none/minimal fibrosis (F0-F1 / Ishak 0-2).",
        "raw_etiology_mapping": raw_et_mappings,
        "hcc_inserm_fr_2015": summarize_df(cohorts["hcc_inserm_fr_2015"], "hcc_inserm_fr_2015"),
        "lihc_tcga": summarize_df(cohorts["lihc_tcga"], "lihc_tcga"),
        "pooled": summarize_df(cohorts["pooled"], "pooled"),
    }

    # Export tidy CSV module4_ishak_by_etiology.csv
    csv_rows = []
    for cname in ("hcc_inserm_fr_2015", "lihc_tcga", "pooled"):
        for et_g, vals in ishak_res[cname]["by_etiology_group"].items():
            csv_rows.append({"cohort": cname, "etiology": et_g, **vals})
    pd.DataFrame(csv_rows).to_csv(TAB / "module4_ishak_by_etiology.csv", index=False)

    return ishak_res, prov


def main() -> None:
    who_res, who_prov = run_who()
    ishak_res, ishak_prov = run_ishak()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "who": who_res,
        "ishak": ishak_res,
        "provenance": who_prov + ishak_prov,
    }
    out_path = RES / "module4_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print concise headline summary
    w = who_res
    ps = w["paired_summary"]
    print(f"=== WHO MORTALITY (Feb 2026 release) ===")
    print(f"Countries 2000+ (both K70/K74 & C22): {w['n_countries_any_2000plus_both_causes']} | Late >=2015: {w['n_countries_late_ge2015']} | Paired early+late: {w['n_countries_paired_early_and_late']}")
    print(f"Cirrhosis ASDR % change median: {ps['cirrhosis_pct_change_median']:+.1f}% (IQR {ps['cirrhosis_pct_change_iqr'][0]:+.1f}% to {ps['cirrhosis_pct_change_iqr'][1]:+.1f}%); inc={ps['cirrhosis_n_increasing']}, dec={ps['cirrhosis_n_decreasing']}")
    print(f"Liver cancer ASDR % change median: {ps['liver_cancer_pct_change_median']:+.1f}% (IQR {ps['liver_cancer_pct_change_iqr'][0]:+.1f}% to {ps['liver_cancer_pct_change_iqr'][1]:+.1f}%); inc={ps['liver_cancer_n_increasing']}, dec={ps['liver_cancer_n_decreasing']}")
    print(f"Spearman late cirrhosis vs liver cancer (paired n={ps['spearman_late_cirrhosis_vs_liver_cancer']['n']}): rho={ps['spearman_late_cirrhosis_vs_liver_cancer']['rho']:.3f} (p={ps['spearman_late_cirrhosis_vs_liver_cancer']['p']:.3g}) | all late (n={w['all_late_countries_spearman']['n']}): rho={w['all_late_countries_spearman']['rho']:.3f} (p={w['all_late_countries_spearman']['p']:.3g})")
    print(f"HCC (C220) share of C22 ({w['hcc_c220_share_of_c22']['n_countries_with_c220_ge2015']} countries): {w['hcc_c220_share_of_c22']['hcc_share_pct']:.1f}%")
    u = w["usa"]
    fmt2 = lambda v: f"{v:.2f}" if v is not None else "NA"
    print(f"USA ({u['years_covered']}, n={u['n_years']}): Cirrhosis 2017-19={fmt2(u['cirrhosis_2017_2019_mean_asdr'])} -> 2020+={fmt2(u['cirrhosis_2020_latest_mean_asdr'])}; ALD 2017-19={fmt2(u['ald_2017_2019_mean_asdr'])} -> 2020+={fmt2(u['ald_2020_latest_mean_asdr'])}; LiverCa 2017-19={fmt2(u['liver_cancer_2017_2019_mean_asdr'])} -> 2020+={fmt2(u['liver_cancer_2020_latest_mean_asdr'])}; HCC 2017-19={fmt2(u['hcc_2017_2019_mean_asdr'])} -> 2020+={fmt2(u['hcc_2020_latest_mean_asdr'])}")

    print("\n=== HISTOPATHOLOGY (INSERM n=243 + TCGA n=218 = 461) ===")
    for cname in ("hcc_inserm_fr_2015", "lihc_tcga", "pooled"):
        x = ishak_res[cname]
        print(f"{cname:20s}: N={x['n']} | Non-cirrhotic={x['non_cirrhotic_n']}/{x['n']} ({x['non_cirrhotic_pct']:.1f}%, 95% CI {x['non_cirrhotic_ci_lo']:.1f}-{x['non_cirrhotic_ci_hi']:.1f}%) | Minimal={x['minimal_fibrosis_n']}/{x['n']} ({x['minimal_fibrosis_pct']:.1f}%) | chi2 p={x['chi2_p_across_etiology_groups']:.3g}")
        for et, ev in x["by_etiology_group"].items():
            print(f"    {et:20s}: n={ev['n']:3d} | non-cirrhotic={ev['non_cirrhotic_n']:3d} ({ev['non_cirrhotic_pct']:5.1f}%, CI {ev['non_cirrhotic_ci_lo']:4.1f}-{ev['non_cirrhotic_ci_hi']:4.1f}%) | minimal={ev['minimal_fibrosis_pct']:4.1f}%")


if __name__ == "__main__":
    main()
