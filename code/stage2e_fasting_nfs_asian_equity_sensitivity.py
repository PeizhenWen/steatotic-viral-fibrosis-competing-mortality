#!/usr/bin/env python3
"""
Stage 2e (Fasting-Glucose NFS, Asian Lean-BMI, and Strict-20% Equity Sensitivity Analyses):
Empirically audits and freezes exact JKn complex-survey estimates for:
  (A) Study-02: Original Angulo NFS (IFG >=100 mg/dL or T2DM; and WHO/Angulo 2007 IFG >=110 mg/dL or T2DM)
      versus HbA1c-adapted NFS in NHANES fasting subsamples (2021-2023 WTSAF2YR n=2,471; pooled WTSAF* n=5,799)
      for AUROC, published cutoff (-1.455) referral/sensitivity, and strict 20.00% equal-capacity contrasts.
  (B) Study-06: Non-Hispanic Asian vs Non-Asian MASLD & steatosis prevalence at BMI <23.0, 23.0-24.9, and <25.0 kg/m2
      under both ethnicity-specific (Delphi BMI >=23 for Asian) and common adiposity (BMI >=25 or waist >=94/80 cm) criteria.
  (C) Study-05: Strict 20.00% equal-capacity subgroup FNR and Equal Opportunity Difference (EOD) audit across
      BMI, Age, T2DM, Race/ethnicity, and Probe (pooled N=11,540, LSM >=15 kPa) with JKn 95% CIs.
  (D) Study-11: Complete reconciliation of omitted etiology ('SLD, alcohol unrecorded', 'Cryptogenic SLD') and
      race/ethnicity ('Other/Multiracial') strata for the health-equity table.

Output: results/fasting_nfs_asian_equity_sensitivity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
RES = ROOT / "results"
sys.path.insert(0, str(CODE))

from survey_utils import Design, p_from_reps, wauc_vec
from stage2d_strict_equal_capacity_jkn import exact_capacity_indicator, ci_pack


def load_analytic() -> pd.DataFrame:
    df = pd.read_csv(RES / "derived/vcte_analytic.csv", low_memory=False)
    bool_cols = [
        "analytic_primary", "t2dm", "t2dm_fast", "ifg_or_dm",
        "any_cmrf", "any_cmrf_fast", "asian", "sld", "viral",
        "probe_xl", "cmrf_adip", "cmrf_gluc", "cmrf_bp", "cmrf_hdl",
    ]
    for c in bool_cols:
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    df["stratum"] = df["cycle"] + "_" + df["SDMVSTRA"].astype(int).astype(str)
    A = df[df["analytic_primary"]].copy().reset_index(drop=True)
    assert len(A) == 11540 and int(A["lsm15"].sum()) == 280 and int(A["lsm12"].sum()) == 451
    return A


def run_original_angulo_nfs(A: pd.DataFrame) -> dict:
    out = {}
    for sub_name, sub_df, is_pooled in [
        ("fasting_2021_2023_wtsaf2yr", A[(A["cycle"] == "2021-2023") & (A["w_fast"].fillna(0) > 0) & A["LBXGLU"].notna()].copy(), False),
        ("fasting_pooled_wtsaf", A[(A["w_fast"].fillna(0) > 0) & A["LBXGLU"].notna()].copy(), True),
    ]:
        sub_df = sub_df.reset_index(drop=True)
        if is_pooled:
            w = sub_df["w_fast"].to_numpy(float) * sub_df["cycle"].map({"2017-2020": 3.2, "2021-2023": 2.0}).to_numpy(float) / 5.2
        else:
            w = sub_df["w_fast"].to_numpy(float)
        des = Design(w, sub_df["stratum"].to_numpy(), sub_df["SDMVPSU"].to_numpy())
        R = des.rep.shape[1]
        sub_out = {"n": int(len(sub_df)), "df": int(des.df), "replicates": int(R), "definitions": {}}

        for def_key, gcut in [("original_ifg100_or_dm", 100.0), ("original_ifg110_or_dm", 110.0)]:
            orig_ind = (sub_df["t2dm_fast"] | (sub_df["LBXGLU"] >= gcut)).astype(float)
            mod_ind = sub_df["ifg_or_dm"].astype(float)
            nfs_orig = (
                -1.675 + 0.037 * sub_df["age"] + 0.094 * sub_df["BMXBMI"]
                + 1.13 * orig_ind + 0.99 * sub_df["LBXSASSI"] / sub_df["LBXSATSI"]
                - 0.013 * sub_df["LBXPLTSI"] - 0.66 * sub_df["LBXSAL"]
            ).to_numpy(float)
            nfs_mod = sub_df["nfs"].to_numpy(float)
            safe_s = sub_df["safe"].to_numpy(float)
            fib4_s = sub_df["fib4"].to_numpy(float)

            # Published cutoff >= -1.455
            ref_orig0 = float((w * (nfs_orig >= -1.455)).sum() / w.sum())
            ref_orig_r = np.array([float((des.rep[:, r] * (nfs_orig >= -1.455)).sum() / des.rep[:, r].sum()) for r in range(R)])
            ref_mod0 = float((w * (nfs_mod >= -1.455)).sum() / w.sum())
            ref_mod_r = np.array([float((des.rep[:, r] * (nfs_mod >= -1.455)).sum() / des.rep[:, r].sum()) for r in range(R)])

            def_res = {
                "reclassified_n": int((orig_ind != mod_ind).sum()),
                "reclassified_pct": float((orig_ind != mod_ind).mean() * 100.0),
                "published_cutoff_referral_orig": ci_pack(des, ref_orig0, ref_orig_r),
                "published_cutoff_referral_mod": ci_pack(des, ref_mod0, ref_mod_r),
                "endpoints": {},
            }

            for ycol in ["lsm12", "lsm15"]:
                y = (sub_df[ycol] == 1).to_numpy(float)
                # AUROCs
                au_o0 = float(wauc_vec(nfs_orig, y, w))
                au_or = np.array([float(wauc_vec(nfs_orig, y, des.rep[:, r])) for r in range(R)])
                au_m0 = float(wauc_vec(nfs_mod, y, w))
                au_mr = np.array([float(wauc_vec(nfs_mod, y, des.rep[:, r])) for r in range(R)])

                # Strict 20.00% equal capacity
                def eval20(s_arr):
                    ind0, thr0, _ = exact_capacity_indicator(s_arr, w, 0.20)
                    s0 = float((w * ind0 * y).sum() / (w * y).sum())
                    d0 = float((w * ind0 * y).sum() / w.sum() * 1000.0)
                    sr, dr = np.zeros(R), np.zeros(R)
                    for r in range(R):
                        wr = des.rep[:, r]
                        ir, _, _ = exact_capacity_indicator(s_arr, wr, 0.20)
                        sr[r] = float((wr * ir * y).sum() / (wr * y).sum())
                        dr[r] = float((wr * ir * y).sum() / wr.sum() * 1000.0)
                    return thr0, s0, sr, d0, dr

                thr_o, so, sor, do, dor = eval20(nfs_orig)
                thr_m, sm, smr, dm, dmr = eval20(nfs_mod)
                _, ss, ssr, ds, dsr = eval20(safe_s)
                _, sf, sfr, df_, dfr = eval20(fib4_s)

                def_res["endpoints"][ycol] = {
                    "cases_unweighted": int(y.sum()),
                    "auroc_orig_nfs": ci_pack(des, au_o0, au_or),
                    "auroc_mod_nfs": ci_pack(des, au_m0, au_mr),
                    "strict20_cutoff_orig_nfs": float(thr_o),
                    "strict20_sens_orig_nfs": ci_pack(des, so, sor),
                    "strict20_sens_mod_nfs": ci_pack(des, sm, smr),
                    "strict20_sens_safe": ci_pack(des, ss, ssr),
                    "strict20_sens_fib4": ci_pack(des, sf, sfr),
                    "orig_nfs_minus_fib4_sens": ci_pack(des, so - sf, sor - sfr, null=0.0),
                    "orig_nfs_minus_fib4_yield": ci_pack(des, do - df_, dor - dfr, null=0.0),
                    "orig_nfs_minus_safe_sens": ci_pack(des, so - ss, sor - ssr, null=0.0),
                    "orig_nfs_minus_mod_nfs_sens": ci_pack(des, so - sm, sor - smr, null=0.0),
                }
            sub_out["definitions"][def_key] = def_res
        out[sub_name] = sub_out
    return out


def run_asian_masld_audit(A: pd.DataFrame) -> dict:
    w_pool = A["w_lab"].to_numpy(float) * A["cycle"].map({"2017-2020": 3.2, "2021-2023": 2.0}).to_numpy(float) / 5.2
    des = Design(w_pool, A["stratum"].to_numpy(), A["SDMVPSU"].to_numpy())
    R = des.rep.shape[1]

    waist_cut = np.where(A["male"] == 1, 94.0, 80.0)
    cmrf_adip_common = (A["BMXBMI"] >= 25.0) | (A["BMXWAIST"] >= waist_cut)
    any_cmrf_common = cmrf_adip_common | A["cmrf_gluc"] | A["cmrf_bp"] | A["cmrf_hdl"]
    masld_eth = (A["etiology"] == "MASLD").to_numpy(float)
    masld_common = ((~A["viral"]) & A["sld"] & any_cmrf_common & (A["alc_cat"] == "low")).to_numpy(float)
    steat = A["sld"].to_numpy(float)
    lsm8 = A["lsm8"].to_numpy(float)
    lsm15 = A["lsm15"].to_numpy(float)

    def domain_prev(mask_bool: np.ndarray, y_arr: np.ndarray):
        idx = mask_bool.astype(float)
        e0 = float((w_pool * idx * y_arr).sum() / (w_pool * idx).sum())
        er = np.array([float((des.rep[:, r] * idx * y_arr).sum() / (des.rep[:, r] * idx).sum()) for r in range(R)])
        return ci_pack(des, e0, er), e0, er

    groups = {
        "nh_asian_bmi_lt23": (A["asian"] & (A["BMXBMI"] < 23.0)).to_numpy(),
        "non_asian_bmi_lt23": ((~A["asian"]) & (A["BMXBMI"] < 23.0)).to_numpy(),
        "nh_asian_bmi_23_24.9": (A["asian"] & (A["BMXBMI"] >= 23.0) & (A["BMXBMI"] < 25.0)).to_numpy(),
        "non_asian_bmi_23_24.9": ((~A["asian"]) & (A["BMXBMI"] >= 23.0) & (A["BMXBMI"] < 25.0)).to_numpy(),
        "nh_asian_bmi_lt25": (A["asian"] & (A["BMXBMI"] < 25.0)).to_numpy(),
        "non_asian_bmi_lt25": ((~A["asian"]) & (A["BMXBMI"] < 25.0)).to_numpy(),
    }
    res = {"subgroups": {}, "contrasts": {}}
    raw_reps = {}
    for gname, mask in groups.items():
        p_eth, e_eth, r_eth = domain_prev(mask, masld_eth)
        p_com, e_com, r_com = domain_prev(mask, masld_common)
        p_st, _, _ = domain_prev(mask, steat)
        p_8, _, _ = domain_prev(mask, lsm8)
        p_15, _, _ = domain_prev(mask, lsm15)
        raw_reps[gname] = {"eth": (e_eth, r_eth), "com": (e_com, r_com)}
        res["subgroups"][gname] = {
            "n": int(mask.sum()),
            "steatosis_cap274": p_st,
            "masld_delphi_eth_bmi": p_eth,
            "masld_common_bmi25": p_com,
            "lsm_ge8": p_8,
            "lsm_ge15": p_15,
        }
    for pair_label, g1, g2 in [
        ("bmi_lt23_asian_minus_nonasian", "nh_asian_bmi_lt23", "non_asian_bmi_lt23"),
        ("bmi_23_24.9_asian_minus_nonasian", "nh_asian_bmi_23_24.9", "non_asian_bmi_23_24.9"),
        ("bmi_lt25_asian_minus_nonasian", "nh_asian_bmi_lt25", "non_asian_bmi_lt25"),
    ]:
        res["contrasts"][pair_label] = {
            "delphi_eth_bmi_diff": ci_pack(
                des,
                raw_reps[g1]["eth"][0] - raw_reps[g2]["eth"][0],
                raw_reps[g1]["eth"][1] - raw_reps[g2]["eth"][1],
                null=0.0,
            ),
            "common_bmi25_diff": ci_pack(
                des,
                raw_reps[g1]["com"][0] - raw_reps[g2]["com"][0],
                raw_reps[g1]["com"][1] - raw_reps[g2]["com"][1],
                null=0.0,
            ),
        }
    return res


def run_strict20_subgroup_equity(A: pd.DataFrame) -> dict:
    w_pool = A["w_lab"].to_numpy(float) * A["cycle"].map({"2017-2020": 3.2, "2021-2023": 2.0}).to_numpy(float) / 5.2
    des = Design(w_pool, A["stratum"].to_numpy(), A["SDMVPSU"].to_numpy())
    R = des.rep.shape[1]
    y = A["lsm15"].to_numpy(float)

    # Precompute strict 20.00% indicators (point + R replicates) for FIB-4, SAFE, NFS
    inds = {}
    for nm, col in [("FIB-4", "fib4"), ("SAFE", "safe"), ("NFS", "nfs")]:
        s = A[col].to_numpy(float)
        i0, thr0, _ = exact_capacity_indicator(s, w_pool, 0.20)
        ir = np.zeros((len(A), R), dtype=float)
        for r in range(R):
            ir[:, r], _, _ = exact_capacity_indicator(s, des.rep[:, r], 0.20)
        inds[nm] = (thr0, i0, ir)

    dims = {
        "BMI": ("bmi_cat", ["<25", "25-29.9", "30-34.9", ">=35"]),
        "Age": ("age_grp", ["<35", "35-64", ">=65"]),
        "Type 2 diabetes": ("t2dm", [True, False]),
        "Race/ethnicity": ("race4", ["Non-Hispanic White", "Non-Hispanic Black", "Hispanic", "Non-Hispanic Asian", "Other/Multiracial"]),
        "Probe": ("probe_xl", [False, True]),
    }
    out = {"pooled_strict_20pct_lsm15": {"thresholds": {k: float(v[0]) for k, v in inds.items()}, "dimensions": {}}}
    for dname, (col, levs) in dims.items():
        d_out = {"strata": {}, "eod_ge30_cases": {}}
        reliable_fnrs = {nm: [] for nm in inds}
        for lv in levs:
            m = (A[col] == lv).to_numpy()
            n_tot = int(m.sum())
            n_pos = int((m & (y == 1)).sum())
            lv_key = ("XL" if lv else "M") if dname == "Probe" else (("Yes" if lv else "No") if dname == "Type 2 diabetes" else str(lv))
            s_out = {"n": n_tot, "n_pos": n_pos}
            for nm in inds:
                _, i0, ir = inds[nm]
                fnr0 = 1.0 - float((w_pool[m] * i0[m] * y[m]).sum() / (w_pool[m] * y[m]).sum())
                fnrr = np.array([1.0 - float((des.rep[m, r] * ir[m, r] * y[m]).sum() / (des.rep[m, r] * y[m]).sum()) for r in range(R)])
                ref0 = float((w_pool[m] * i0[m]).sum() / w_pool[m].sum())
                s_out[nm] = {"fnr": ci_pack(des, fnr0, fnrr), "referral_rate": float(ref0)}
                if n_pos >= 30:
                    reliable_fnrs[nm].append((fnr0, fnrr))
            d_out["strata"][lv_key] = s_out
        for nm in inds:
            if len(reliable_fnrs[nm]) >= 2:
                vals0 = [x[0] for x in reliable_fnrs[nm]]
                eod0 = max(vals0) - min(vals0)
                eodr = np.array([
                    max(x[1][r] for x in reliable_fnrs[nm]) - min(x[1][r] for x in reliable_fnrs[nm])
                    for r in range(R)
                ])
                d_out["eod_ge30_cases"][nm] = ci_pack(des, eod0, eodr)
        out["pooled_strict_20pct_lsm15"]["dimensions"][dname] = d_out
    return out


def run_omitted_strata(A: pd.DataFrame) -> dict:
    w_pool = A["w_lab"].to_numpy(float) * A["cycle"].map({"2017-2020": 3.2, "2021-2023": 2.0}).to_numpy(float) / 5.2
    des = Design(w_pool, A["stratum"].to_numpy(), A["SDMVPSU"].to_numpy())
    R = des.rep.shape[1]
    y = A["lsm15"].to_numpy(float)
    age_adj = np.where(A["age"] >= 65, A["fib4"] >= 2.0, A["fib4"] >= 1.30)
    rules = {
        "FIB-4 >=1.30": (A["fib4"].to_numpy(float) >= 1.30).astype(float),
        "FIB-4 age-adjusted": age_adj.astype(float),
        "Age-adjusted FIB-4 or SAFE >=100": (age_adj | (A["safe"].to_numpy(float) >= 100.0)).astype(float),
        "SAFE >=0": (A["safe"].to_numpy(float) >= 0.0).astype(float),
    }
    out = {}
    for label, mask in [
        ("SLD, alcohol unrecorded", (A["etiology"] == "SLD, alcohol unrecorded").to_numpy()),
        ("Cryptogenic SLD", (A["etiology"] == "Cryptogenic SLD").to_numpy()),
        ("Other/Multiracial", (A["race4"] == "Other/Multiracial").to_numpy()),
    ]:
        n_tot = int(mask.sum())
        n_pos = int((mask & (y == 1)).sum())
        prev0 = float((w_pool[mask] * y[mask]).sum() / w_pool[mask].sum())
        prevr = np.array([float((des.rep[mask, r] * y[mask]).sum() / des.rep[mask, r].sum()) for r in range(R)])
        entry = {"n": n_tot, "n_pos": n_pos, "prevalence": ci_pack(des, prev0, prevr), "rules": {}}
        if n_pos > 0:
            for rname, rflag in rules.items():
                fnr0 = 1.0 - float((w_pool[mask] * rflag[mask] * y[mask]).sum() / (w_pool[mask] * y[mask]).sum())
                fnrr = np.array([
                    1.0 - float((des.rep[mask, r] * rflag[mask] * y[mask]).sum() / (des.rep[mask, r] * y[mask]).sum())
                    for r in range(R)
                ])
                entry["rules"][rname] = ci_pack(des, fnr0, fnrr)
        out[label] = entry
    return out


def main():
    A = load_analytic()
    out = {
        "original_angulo_nfs": run_original_angulo_nfs(A),
        "asian_masld_audit": run_asian_masld_audit(A),
        "strict20_subgroup_equity": run_strict20_subgroup_equity(A),
        "omitted_strata": run_omitted_strata(A),
    }
    out_path = RES / "fasting_nfs_asian_equity_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    # Print concise highlights
    print("\n=== Study-02 Highlights (IFG>=100 or DM) ===")
    for k in ["fasting_2021_2023_wtsaf2yr", "fasting_pooled_wtsaf"]:
        d = out["original_angulo_nfs"][k]["definitions"]["original_ifg100_or_dm"]
        print(f"  {k}: reclass={d['reclassified_n']} ({d['reclassified_pct']:.1f}%), ref(-1.455)={d['published_cutoff_referral_orig']['est']*100:.1f}% vs mod {d['published_cutoff_referral_mod']['est']*100:.1f}%")
        for ep in ["lsm12", "lsm15"]:
            e = d["endpoints"][ep]
            df = e["orig_nfs_minus_fib4_sens"]
            dy = e["orig_nfs_minus_fib4_yield"]
            ds = e["orig_nfs_minus_safe_sens"]
            print(f"    {ep}: AUROC orig={e['auroc_orig_nfs']['est']:.3f} vs mod={e['auroc_mod_nfs']['est']:.3f} | sens orig={e['strict20_sens_orig_nfs']['est']*100:.2f}% | vs FIB-4 {df['est']*100:+.2f}pp ({df['lo']*100:.2f} to {df['hi']*100:.2f}, P={df['p']:.4g}), dY={dy['est']:+.2f} ({dy['lo']:.2f} to {dy['hi']:.2f}, P={dy['p']:.4g}) | vs SAFE {ds['est']*100:+.2f}pp (P={ds['p']:.4g})")
    print("\n=== Study-06 Highlights ===")
    for k, v in out["asian_masld_audit"]["subgroups"].items():
        print(f"  {k:24s}: n={v['n']:4d}, CAP={v['steatosis_cap274']['est']*100:4.1f}%, MASLD(eth)={v['masld_delphi_eth_bmi']['est']*100:4.1f}% ({v['masld_delphi_eth_bmi']['lo']*100:.1f}-{v['masld_delphi_eth_bmi']['hi']*100:.1f}), MASLD(common)={v['masld_common_bmi25']['est']*100:4.1f}% ({v['masld_common_bmi25']['lo']*100:.1f}-{v['masld_common_bmi25']['hi']*100:.1f})")
    for k, v in out["asian_masld_audit"]["contrasts"].items():
        print(f"  {k}: eth P={v['delphi_eth_bmi_diff']['p']:.4g}, common P={v['common_bmi25_diff']['p']:.4g}")
    print("\n=== Study-05 Strict 20% EOD Highlights ===")
    for dim, dv in out["strict20_subgroup_equity"]["pooled_strict_20pct_lsm15"]["dimensions"].items():
        eods = {nm: f"{v['est']*100:.1f}pp ({v['lo']*100:.1f}-{v['hi']*100:.1f})" for nm, v in dv["eod_ge30_cases"].items()}
        print(f"  {dim:16s}: {eods}")


if __name__ == "__main__":
    main()
