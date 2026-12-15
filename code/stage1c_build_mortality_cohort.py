#!/usr/bin/env python3
"""Stage 1c — build the strictly non-overlapping NHANES 1999-2016 mortality-linked analytic cohort.

Links nine NHANES cycles to the NCHS public-use linked mortality files (follow-up through 31 Dec 2019) and derives
FIB-4, SAFE, APRI and NFS from baseline laboratory data. Cause of death uses only the official public-use
UCOD_LEADING recode (001 heart disease, 002 malignant neoplasms, 005 cerebrovascular, 007 diabetes, 010 all other
residual causes); no liver-specific code exists in the public file and none is constructed.
Output: _WORK/03_results/derived/mortality_analytic.csv and mortality_flow.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from survey_helpers import read_xpt

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "_WORK/01_raw_data/validation"
H = VAL / "nhanes_1999_2016"
NDI = VAL / "nchs_ndi_1999_2016"
OUT = ROOT / "_WORK/03_results/derived"
SUFFIX = {1999: "", 2001: "_B", 2003: "_C", 2005: "_D", 2007: "_E", 2009: "_F", 2011: "_G", 2013: "_H", 2015: "_I"}
UNIT_WEEKS = {1: 1.0, 2: 4.345, 3: 52.0}


def read_mort(path: Path) -> pd.DataFrame:
    rows = []
    for ln in path.read_text(encoding="ascii", errors="ignore").splitlines():
        if len(ln) < 48:
            ln = ln.ljust(48)

        def num(a, b):
            s = ln[a - 1:b].strip()
            return float(s) if s not in ("", ".") and s.replace(".", "").isdigit() else np.nan
        rows.append({"SEQN": int(ln[0:6]), "ELIGSTAT": num(15, 15), "MORTSTAT": num(16, 16), "UCOD": num(17, 19),
                     "PERMTH_INT": num(43, 45), "PERMTH_EXM": num(46, 48)})
    return pd.DataFrame(rows)


def load(yr: int) -> pd.DataFrame:
    sx = SUFFIX[yr]
    lab = {1999: ("LAB18", "LAB25", "LAB10", "LAB02"), 2001: ("L40_B", "L25_B", "L10_B", "L02_B"),
           2003: ("L40_C", "L25_C", "L10_C", "L02_C")}.get(yr, (f"BIOPRO{sx}", f"CBC{sx}", f"GHB{sx}", None))
    demo = read_xpt(H / f"DEMO{sx}.xpt", ["SEQN", "RIDSTATR", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "RIDEXPRG",
                                         "WTMEC2YR", "WTMEC4YR", "SDMVPSU", "SDMVSTRA"])
    bio = read_xpt(H / f"{lab[0]}.xpt", ["SEQN", "LBXSASSI", "LBXSATSI", "LBXSAL", "LBXSGB"])
    cbc = read_xpt(H / f"{lab[1]}.xpt", ["SEQN", "LBXPLTSI"])
    ghb = read_xpt(H / f"{lab[2]}.xpt", ["SEQN", "LBXGH"])
    bmx = read_xpt(H / f"BMX{sx}.xpt", ["SEQN", "BMXBMI", "BMXWAIST"])
    diq = read_xpt(H / f"DIQ{sx}.xpt", ["SEQN", "DIQ010", "DIQ050", "DIQ070"])
    smq = read_xpt(H / f"SMQ{sx}.xpt", ["SEQN", "SMQ020", "SMQ040"])
    alq = read_xpt(H / f"ALQ{sx}.xpt")
    alq = alq.rename(columns={"ALD100": "ALQ12", "ALQ100": "ALQ12", "ALQ101": "ALQ12"})
    alq = alq[[c for c in ["SEQN", "ALQ12", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ130"] if c in alq.columns]]
    if lab[3]:
        hep = read_xpt(H / f"{lab[3]}.xpt", ["SEQN", "LBDHBG", "LBDHCV", "LBXHCR"])
    else:
        hep = read_xpt(H / f"HEPBD{sx}.xpt", ["SEQN", "LBDHBG"]).merge(
            read_xpt(H / f"HEPC{sx}.xpt", ["SEQN", "LBDHCV", "LBXHCR"]), on="SEQN", how="outer")
    mort = read_mort(NDI / f"NHANES_{yr}_{yr + 1}_MORT_2019_PUBLIC.dat")
    m = mort.merge(demo, on="SEQN", how="left")
    for t in (bio, cbc, ghb, bmx, diq, smq, alq, hep):
        m = m.merge(t, on="SEQN", how="left")
    m["cycle_start"] = yr
    return m


def main():
    raw = pd.concat([load(y) for y in SUFFIX], ignore_index=True)
    flow = {"linked_records": int(len(raw))}
    m = raw[raw.ELIGSTAT == 1].copy()
    flow["eligible_linked"] = int(len(m))
    flow["eligible_deaths"] = int((m.MORTSTAT == 1).sum())
    m = m[m.RIDAGEYR >= 20]
    flow["age_ge20"] = int(len(m))
    m = m[m.RIDSTATR == 2]
    flow["mec_examined"] = int(len(m))
    m = m[m.RIDEXPRG != 1]
    flow["non_pregnant"] = int(len(m))
    lab_ok = m.LBXSASSI.gt(0) & m.LBXSATSI.gt(0) & m.LBXPLTSI.gt(0) & m.LBXSGB.gt(0) & m.LBXSAL.gt(0) & m.BMXBMI.gt(0)
    m = m[lab_ok]
    flow["complete_nit_components"] = int(len(m))
    m = m[m.PERMTH_EXM.notna() & m.MORTSTAT.notna()]
    flow["with_followup"] = int(len(m))

    m["wt"] = np.where(m.cycle_start <= 2001, m.WTMEC4YR * 2.0 / 9.0, m.WTMEC2YR / 9.0)
    m = m[m.wt > 0].copy()
    flow["positive_weight_final"] = int(len(m))
    m["age"] = m.RIDAGEYR
    m["male"] = (m.RIAGENDR == 1).astype(int)
    m["race"] = m.RIDRETH1.map({1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
                                4: "Non-Hispanic Black", 5: "Other/Multiracial"})
    m["race4"] = m.race.replace({"Mexican American": "Hispanic", "Other Hispanic": "Hispanic"})
    m["t2dm"] = (m.DIQ010 == 1) | (m.DIQ050 == 1) | (m.DIQ070 == 1) | (m.LBXGH >= 6.5)
    m["ifg_or_dm"] = m.t2dm | (m.LBXGH >= 5.7) | (m.DIQ010 == 3)
    m["smoke"] = np.select([m.SMQ020 == 2, (m.SMQ020 == 1) & (m.SMQ040 == 3), (m.SMQ020 == 1) & m.SMQ040.isin([1, 2])],
                           ["never", "former", "current"], "missing")
    freq_wk = m.ALQ120Q.where(m.ALQ120Q.between(0, 365)) / m.ALQ120U.map(UNIT_WEEKS)
    freq_wk = np.where(m.ALQ120Q == 0, 0.0, freq_wk)
    freq_wk = np.where((m.ALQ12 == 2) & pd.isna(freq_wk), 0.0, freq_wk)
    drinks = m.ALQ130.where(m.ALQ130.between(1, 30))
    drinks = np.where(np.asarray(freq_wk) == 0, 0.0, drinks)
    m["alc_gwk"] = np.asarray(freq_wk, float) * np.asarray(drinks, float) * 14.0
    lo = np.where(m.male == 1, 210.0, 140.0)
    hi = np.where(m.male == 1, 420.0, 350.0)
    m["alc_cat"] = np.select([m.alc_gwk.isna(), m.alc_gwk < lo, m.alc_gwk <= hi], ["missing", "low", "moderate"], "heavy")
    m["viral"] = (m.LBDHBG == 1) | (m.LBXHCR == 1) | ((m.LBDHCV == 1) & m.LBXHCR.isna())
    ast, alt, plt, alb, glob, bmi = m.LBXSASSI, m.LBXSATSI, m.LBXPLTSI, m.LBXSAL, m.LBXSGB, m.BMXBMI
    m["fib4"] = m.age * ast / (plt * np.sqrt(alt))
    m["apri"] = (ast / 40.0) / plt * 100.0
    m["safe"] = (2.97 * m.age + 5.99 * bmi.clip(upper=40) + 62.85 * m.t2dm.astype(float) + 154.85 * np.log(ast)
                 - 58.23 * np.log(alt) + 195.48 * np.log(glob) - 141.61 * np.log(plt) - 75.0)
    m["nfs"] = (-1.675 + 0.037 * m.age + 0.094 * bmi + 1.13 * m.ifg_or_dm.astype(float) + 0.99 * ast / alt
                - 0.013 * plt - 0.66 * alb)
    m["fib4_cat"] = np.select([m.fib4 < 1.30, m.fib4 <= 2.67], ["low", "indeterminate"], "high")
    m["safe_cat"] = np.select([m.safe < 0, m.safe < 100], ["low", "intermediate"], "high")
    m["apri_cat"] = np.select([m.apri < 0.5, m.apri < 1.0], ["low", "intermediate"], "high")
    m["nfs_cat"] = np.select([m.nfs < -1.455, m.nfs <= 0.676], ["low", "indeterminate"], "high")
    f_pos = m.fib4 >= 1.30
    s_pos = m.safe >= 0
    m["phenotype"] = np.select([~f_pos & ~s_pos, ~f_pos & s_pos, f_pos & ~s_pos], ["concordant_low", "fib4_low_safe_pos", "fib4_pos_safe_low"], "concordant_pos")
    m["time"] = m.PERMTH_EXM
    m["dead"] = (m.MORTSTAT == 1).astype(int)
    u = m.UCOD
    m["cause"] = np.select([m.dead == 0, u.isin([1, 5]), u == 2, u == 7, u == 10], ["alive", "cardiovascular", "cancer", "diabetes", "residual"], "other_leading")
    m["obese"] = m.BMXBMI >= 30
    m["period"] = np.where(m.cycle_start <= 2005, "1999-2006", "2007-2016")
    keep = ["SEQN", "cycle_start", "period", "SDMVSTRA", "SDMVPSU", "wt", "age", "male", "race", "race4", "t2dm", "smoke", "alc_cat",
            "alc_gwk", "viral", "BMXBMI", "obese", "fib4", "apri", "safe", "nfs", "fib4_cat", "safe_cat", "apri_cat", "nfs_cat",
            "phenotype", "time", "dead", "UCOD", "cause", "LBXSASSI", "LBXSATSI", "LBXPLTSI"]
    m[keep].to_csv(OUT / "mortality_analytic.csv", index=False)
    flow["deaths_final"] = int(m.dead.sum())
    flow["cause_counts_final"] = m.cause.value_counts().to_dict()
    flow["ucod_counts_final"] = {str(int(k)): int(v) for k, v in m.UCOD.dropna().value_counts().sort_index().items()}
    flow["median_followup_months"] = float(m.time.median())
    flow["max_followup_months"] = float(m.time.max())
    flow["person_years"] = float(m.time.sum() / 12.0)
    flow["phenotype_counts"] = m.phenotype.value_counts().to_dict()
    (OUT / "mortality_flow.json").write_text(json.dumps(flow, indent=2), encoding="utf-8")
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
