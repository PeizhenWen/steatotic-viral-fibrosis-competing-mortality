#!/usr/bin/env python3
"""Stage 1b — harmonize the two NHANES VCTE cycles (2017-March 2020; Aug 2021-Aug 2023) into one analytic file.

Derives FIB-4, SAFE, APRI, NFS, cardiometabolic risk factors (full-MEC 4-CMRF primary track and fasting 5-CMRF
sensitivity track), alcohol intake, viral hepatitis status and the 2023 multisociety steatotic liver disease (SLD)
categories. Output: _WORK/03_results/derived/vcte_analytic.csv and vcte_flow.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from survey_helpers import read_xpt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
OUT = ROOT / "_WORK/03_results/derived"
OUT.mkdir(parents=True, exist_ok=True)

CAP_SLD = 274.0  # dB/m, Eddowes 2019 (sensitivity 0.90 for S>=1); 248 and 285 used in sensitivity analyses
FREQ_DAYS_PER_WEEK = {0: 0.0, 1: 7.0, 2: 5.5, 3: 3.5, 4: 2.0, 5: 1.0, 6: 2.5 / 4.345, 7: 1.0 / 4.345,
                      8: 9.0 / 52.0, 9: 4.5 / 52.0, 10: 1.5 / 52.0}


def load_cycle(tag: str) -> pd.DataFrame:
    if tag == "2017-2020":
        d, sx, wmec, wlab, wfast = RAW / "primary", "P_", "WTMECPRP", "WTMECPRP", "WTSAFPRP"
        f = lambda n: d / f"P_{n}.xpt"  # noqa: E731
    else:
        d, sx, wmec, wlab, wfast = RAW / "validation/nhanes_2021_2023", "", "WTMEC2YR", "WTPH2YR", "WTSAF2YR"
        f = lambda n: d / f"{n}_L.xpt"  # noqa: E731
    lux = read_xpt(f("LUX"))
    demo = read_xpt(f("DEMO"), ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "RIDEXPRG", "DMDEDUC2", "INDFMPIR",
                                "SDMVPSU", "SDMVSTRA", "WTMECPRP", "WTMEC2YR"])
    bio = read_xpt(f("BIOPRO"), ["SEQN", "WTPH2YR", "LBXSASSI", "LBXSATSI", "LBXSAL", "LBXSGB", "LBXSTP", "LBXSGTSI"])
    cbc = read_xpt(f("CBC"), ["SEQN", "LBXPLTSI"])
    bmx = read_xpt(f("BMX"), ["SEQN", "BMXBMI", "BMXWAIST"])
    ghb = read_xpt(f("GHB"), ["SEQN", "LBXGH"])
    diq = read_xpt(f("DIQ"), ["SEQN", "DIQ010", "DIQ050", "DIQ070"])
    bpx = read_xpt(f("BPXO"))
    bpq = read_xpt(f("BPQ"))
    hdl = read_xpt(f("HDL"), ["SEQN", "LBDHDD"])
    glu = read_xpt(f("GLU"), ["SEQN", wfast, "LBXGLU"])
    tg = read_xpt(f("TRIGLY"))
    tgcol = "LBXTR" if "LBXTR" in tg.columns else "LBXTLG"
    tg = tg[["SEQN", tgcol]].rename(columns={tgcol: "TG"})
    alq = read_xpt(f("ALQ"), ["SEQN", "ALQ111", "ALQ121", "ALQ130"])
    hbd = read_xpt(f("HEPBD"), ["SEQN", "LBDHBG", "LBXHBC"])
    hcv = read_xpt(f("HEPC"), ["SEQN", "LBXHCR", "LBDHCI"])
    mcq = read_xpt(f("MCQ"), ["SEQN", "MCQ160L", "MCQ170L"])

    m = lux.merge(demo, on="SEQN", how="left")
    for t in (bio, cbc, bmx, ghb, diq, bpx, bpq, hdl, glu, tg, alq, hbd, hcv, mcq):
        m = m.merge(t, on="SEQN", how="left")
    m["cycle"] = tag
    m["w_mec"] = m[wmec]
    m["w_lab"] = m[wlab] if wlab in m.columns else m[wmec]
    m["w_fast"] = m[wfast]
    # blood pressure (mean of available oscillometric readings) and medication flags
    sy = m[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)
    di = m[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
    m["sbp"], m["dbp"] = sy, di
    if tag == "2017-2020":
        m["htn_med"] = (m["BPQ040A"] == 1)
        m["lipid_med"] = (m["BPQ100D"] == 1)
    else:
        m["htn_med"] = (m["BPQ150"] == 1)
        m["lipid_med"] = (m["BPQ101D"] == 1)
    return m


def derive(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["age"] = m["RIDAGEYR"]
    m["male"] = (m["RIAGENDR"] == 1).astype(int)
    race_map = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black",
                6: "Non-Hispanic Asian", 7: "Other/Multiracial"}
    m["race"] = m["RIDRETH3"].map(race_map)
    m["race4"] = m["race"].replace({"Mexican American": "Hispanic", "Other Hispanic": "Hispanic"})
    m["asian"] = (m["RIDRETH3"] == 6)
    m["lsm"], m["iqrm"], m["cap"] = m["LUXSMED"], m["LUXSIQRM"], m["LUXCAPM"]
    m["probe_xl"] = m["LUAPNME"].astype(str).str.contains("XL")
    m["reliable"] = (m["iqrm"] <= 30) | (m["lsm"] < 7.1)  # Baveno VII: IQR/M <=30% (applies to LSM >7.1 kPa)
    m["reliable_strict"] = m["iqrm"] <= 30
    ast, alt, plt, alb, glob = m["LBXSASSI"], m["LBXSATSI"], m["LBXPLTSI"], m["LBXSAL"], m["LBXSGB"]
    bmi = m["BMXBMI"]
    # diabetes (full-MEC definition) and prediabetes
    m["dm_dx"] = (m["DIQ010"] == 1)
    m["dm_med"] = (m["DIQ050"] == 1) | (m["DIQ070"] == 1)
    m["t2dm"] = m["dm_dx"] | m["dm_med"] | (m["LBXGH"] >= 6.5)
    m["t2dm_fast"] = m["t2dm"] | (m["LBXGLU"] >= 126)
    m["ifg_or_dm"] = m["t2dm"] | (m["LBXGH"] >= 5.7) | (m["DIQ010"] == 3)
    ok_lab = ast.gt(0) & alt.gt(0) & plt.gt(0)
    m["fib4"] = np.where(ok_lab, m["age"] * ast / (plt * np.sqrt(alt)), np.nan)
    m["apri"] = np.where(ok_lab, (ast / 40.0) / plt * 100.0, np.nan)
    bmi40 = bmi.clip(upper=40)
    ok_safe = ok_lab & glob.gt(0) & bmi.notna()
    m["safe"] = np.where(ok_safe, 2.97 * m["age"] + 5.99 * bmi40 + 62.85 * m["t2dm"].astype(float)
                         + 154.85 * np.log(ast) - 58.23 * np.log(alt) + 195.48 * np.log(glob)
                         - 141.61 * np.log(plt) - 75.0, np.nan)
    ok_nfs = ok_lab & alb.gt(0) & bmi.notna()
    m["nfs"] = np.where(ok_nfs, -1.675 + 0.037 * m["age"] + 0.094 * bmi + 1.13 * m["ifg_or_dm"].astype(float)
                        + 0.99 * ast / alt - 0.013 * plt - 0.66 * alb, np.nan)
    # cardiometabolic risk factors (2023 Delphi). Primary track: 4 CMRFs available in full MEC sample
    waist_cut = np.where(m["male"] == 1, 94.0, 80.0)
    bmi_cut = np.where(m["asian"], 23.0, 25.0)
    m["cmrf_adip"] = (bmi >= bmi_cut) | (m["BMXWAIST"] >= waist_cut)
    m["cmrf_gluc"] = (m["LBXGH"] >= 5.7) | m["t2dm"] | (m["DIQ010"] == 3)
    m["cmrf_bp"] = (m["sbp"] >= 130) | (m["dbp"] >= 85) | m["htn_med"]
    m["cmrf_hdl"] = np.where(m["male"] == 1, m["LBDHDD"] < 40, m["LBDHDD"] < 50) | m["lipid_med"]
    m["cmrf_tg"] = (m["TG"] >= 150) | m["lipid_med"]
    m["cmrf_gluc_fast"] = m["cmrf_gluc"] | (m["LBXGLU"] >= 100)
    m["any_cmrf"] = m[["cmrf_adip", "cmrf_gluc", "cmrf_bp", "cmrf_hdl"]].any(axis=1)
    m["any_cmrf_fast"] = m[["cmrf_adip", "cmrf_gluc_fast", "cmrf_bp", "cmrf_hdl", "cmrf_tg"]].any(axis=1)
    m["n_cmrf"] = m[["cmrf_adip", "cmrf_gluc", "cmrf_bp", "cmrf_hdl"]].sum(axis=1)
    # alcohol (grams/week; US standard drink = 14 g)
    freq = m["ALQ121"].map(FREQ_DAYS_PER_WEEK)
    freq = np.where(m["ALQ111"] == 2, 0.0, freq)
    drinks = m["ALQ130"].where(m["ALQ130"].between(1, 30))
    drinks = np.where(np.asarray(freq) == 0, 0.0, drinks)
    m["alc_gwk"] = np.asarray(freq, float) * np.asarray(drinks, float) * 14.0
    lo_cut = np.where(m["male"] == 1, 210.0, 140.0)
    hi_cut = np.where(m["male"] == 1, 420.0, 350.0)
    m["alc_cat"] = np.select([m["alc_gwk"].isna(), m["alc_gwk"] < lo_cut, m["alc_gwk"] <= hi_cut],
                             ["missing", "low", "moderate"], "heavy")
    # viral hepatitis: HBsAg positive or HCV RNA positive
    m["hbsag"] = (m["LBDHBG"] == 1)
    m["hcv_rna"] = (m["LBXHCR"] == 1)
    m["viral"] = m["hbsag"] | m["hcv_rna"]
    m["sld"] = m["cap"] >= CAP_SLD

    def etiology(sld, cmrf):
        """MASLD requires recorded alcohol intake below the sex-specific threshold.
        Unrecorded alcohol is not treated as low intake.
        """
        alc = m["alc_cat"]
        return np.select(
            [m["viral"],
             sld & (alc == "heavy"),
             sld & cmrf & (alc == "moderate"),
             sld & cmrf & (alc == "low"),
             sld & ~cmrf & (alc == "moderate"),
             sld & (alc == "missing"),
             sld],
            ["Viral hepatitis", "ALD", "MetALD", "MASLD", "ALD", "SLD, alcohol unrecorded", "Cryptogenic SLD"],
            "No SLD")

    m["etiology"] = etiology(m["sld"], m["any_cmrf"])
    m["etiology_fast"] = etiology(m["sld"], m["any_cmrf_fast"])
    m["etiology_cap248"] = etiology(m["cap"] >= 248, m["any_cmrf"])
    m["etiology_cap285"] = etiology(m["cap"] >= 285, m["any_cmrf"])
    m["age_grp"] = pd.cut(m["age"], [0, 34.999, 64.999, 200], labels=["<35", "35-64", ">=65"]).astype(str)
    m["bmi_cat"] = pd.cut(bmi, [0, 24.999, 29.999, 34.999, 200], labels=["<25", "25-29.9", "30-34.9", ">=35"]).astype(str)
    m["lean_asian"] = m["asian"] & bmi.between(23, 24.999)
    for t in (8, 12, 15, 20):
        m[f"lsm{t}"] = (m["lsm"] >= t).astype(int)
    return m


def main():
    raw = pd.concat([load_cycle("2017-2020"), load_cycle("2021-2023")], ignore_index=True)
    flow = {}
    for cyc, g in raw.groupby("cycle"):
        f = {"lux_records": int(len(g)), "complete_vcte_all_ages": int((g["LUAXSTAT"] == 1).sum())}
        g = g[g["LUAXSTAT"] == 1]
        g = g[g["RIDAGEYR"] >= 20]
        f["adults_ge20"] = int(len(g))
        g = g[g["RIDEXPRG"] != 1]
        f["non_pregnant"] = int(len(g))
        lab_ok = g["LBXSASSI"].gt(0) & g["LBXSATSI"].gt(0) & g["LBXPLTSI"].gt(0)
        g = g[lab_ok]
        f["with_fib4_labs"] = int(len(g))
        flow[cyc] = f
    raw = raw[(raw["LUAXSTAT"] == 1)].copy()
    d = derive(raw)
    d["analytic"] = (d["age"] >= 20) & (d["RIDEXPRG"] != 1) & d["fib4"].notna()
    d["analytic_primary"] = d["analytic"] & d["reliable"] & d["safe"].notna() & d["nfs"].notna() & (d["w_lab"] > 0)
    for cyc in flow:
        g = d[(d["cycle"] == cyc) & d["analytic"]]
        flow[cyc]["reliable_iqrm"] = int(g["reliable"].sum())
        flow[cyc]["primary_all_nits"] = int(d[(d["cycle"] == cyc) & d["analytic_primary"]].shape[0])
        flow[cyc]["fasting_subsample_primary"] = int(d[(d["cycle"] == cyc) & d["analytic_primary"] & (d["w_fast"] > 0)].shape[0])
    keep = ["SEQN", "cycle", "SDMVSTRA", "SDMVPSU", "w_mec", "w_lab", "w_fast", "age", "male", "race", "race4", "asian",
            "lsm", "iqrm", "cap", "probe_xl", "reliable", "reliable_strict", "fib4", "apri", "safe", "nfs", "t2dm",
            "t2dm_fast", "ifg_or_dm", "cmrf_adip", "cmrf_gluc", "cmrf_bp", "cmrf_hdl", "cmrf_tg", "any_cmrf",
            "any_cmrf_fast", "n_cmrf", "alc_gwk", "alc_cat", "hbsag", "hcv_rna", "viral", "sld", "etiology",
            "etiology_fast", "etiology_cap248", "etiology_cap285", "age_grp", "bmi_cat", "lean_asian", "BMXBMI",
            "BMXWAIST", "LBXGH", "LBXGLU", "TG", "LBDHDD", "LBXSASSI", "LBXSATSI", "LBXPLTSI", "LBXSAL", "LBXSGB",
            "LBXSGTSI", "sbp", "dbp", "lsm8", "lsm12", "lsm15", "lsm20", "analytic", "analytic_primary", "DMDEDUC2",
            "INDFMPIR", "MCQ160L"]
    d[keep].to_csv(OUT / "vcte_analytic.csv", index=False)
    (OUT / "vcte_flow.json").write_text(json.dumps(flow, indent=2), encoding="utf-8")
    print(json.dumps(flow, indent=2))
    a = d[d["analytic_primary"]]
    print(a.groupby("cycle")[["lsm8", "lsm12", "lsm15", "lsm20"]].sum())
    print(a.groupby(["cycle", "etiology"]).size().unstack(0))
    print(a[["fib4", "safe", "apri", "nfs"]].describe().T)


if __name__ == "__main__":
    main()
