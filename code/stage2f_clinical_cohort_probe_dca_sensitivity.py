#!/usr/bin/env python3
"""
Stage 2f (Guideline At-Risk Cohort, M/XL Probe-Stratified, 1%-10% DCA, Baveno VII, and Alcohol-Bounds Sensitivity Analyses):
Empirically computes and freezes exact JKn complex-survey estimates for all extended sensitivity analyses:
  1. Guideline-targeted Pre-VCTE EHR At-Risk cohort (2021-2023 WTPH2YR n=3,709; capturing 134/136 [98.5%] cACLD)
     and Confirmed MASLD subgroup (2021-2023 WTPH2YR n=1,510 & pooled n=4,156) under strict 20.00% and 25.00%
     equal referral capacity (replicate-internal quantiles, proper NCHS domain subsetting).
  2. M-probe (pooled n=8,555; 84 cACLD) vs XL-probe (pooled n=2,985; 196 cACLD) stratified strict 20.00%
     equal-capacity JKn audits (pooled 2017-2023 and 2021-2023 WTPH2YR) + probe-specific AUROCs.
  3. 2021-2023 WTPH2YR Decision Curve Analysis (pt = 1% to 10%) with exact 95% JKn confidence bands
     (published rules, strict 20.00% equal-capacity rules, Refer All, Refer None) for Supplementary Fig. S1C.
  4. Table S2 Satterthwaite design-df t-tests (df_17_20=25, df_21_23=15) vs normal approximation across all
     VCTE/CAP prevalence drift metrics, reconciling exact 3-decimal P values.
  5. Strict Baveno VII LSM > 15.0 kPa (2021-2023 n=132 vs >=15.0 kPa n=136) strict 20.00% JKn sensitivity.
  6. Unrecorded-alcohol bounds sensitivity (0%, 25%, 50%, 100% of 353 SLD-alcohol-unrecorded adults assigned to
     low-risk vs moderate/heavy alcohol) for MASLD trend (2017-2020 vs 2021-2023) & strict 20.00% detection.
  7. Fairness expansion: Published NFS >= -1.455 EOD (strata >=30 cases) and probe-stratified published/strict-20%
     FNR across FIB-4, SAFE, and NFS (pooled N=11,540, LSM >=15 kPa).

Output: results/clinical_cohort_probe_dca_sensitivity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
RES = ROOT / "results"
sys.path.insert(0, str(CODE))

from survey_utils import Design, p_from_reps, wauc, wprop
from stage2d_strict_equal_capacity_jkn import exact_capacity_indicator, ci_pack, eval_capacity_block

SCORES = {"FIB-4": "fib4", "SAFE": "safe", "APRI": "apri", "NFS": "nfs"}


def load_vcte() -> pd.DataFrame:
    df = pd.read_csv(RES / "derived/vcte_analytic.csv", low_memory=False)
    bool_cols = [
        "analytic_primary", "t2dm", "t2dm_fast", "ifg_or_dm", "any_cmrf", "any_cmrf_fast",
        "asian", "sld", "viral", "probe_xl", "cmrf_adip", "cmrf_gluc", "cmrf_bp", "cmrf_hdl",
        "cmrf_tg", "reliable", "reliable_strict", "hbsag", "hcv_rna",
    ]
    for c in bool_cols:
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    df["stratum"] = df["cycle"] + "_" + df["SDMVSTRA"].astype(int).astype(str)
    return df


def domain_auroc_block(df: pd.DataFrame, des_sub: Design, ycol: str) -> dict:
    y = (df[ycol] == 1).to_numpy(bool)
    raw = {nm: wauc(des_sub, df[col].to_numpy(float), y) for nm, col in SCORES.items()}
    out = {nm: {k: v for k, v in raw[nm].items() if k != "reps"} for nm in SCORES}
    for a, b in [("SAFE", "FIB-4"), ("NFS", "FIB-4"), ("NFS", "SAFE"), ("SAFE", "APRI")]:
        diff = raw[a]["est"] - raw[b]["est"]
        out[f"{a}_minus_{b}"] = ci_pack(des_sub, diff, raw[a]["reps"] - raw[b]["reps"], null=0.0)
    return out


def eval_capacity_custom_y(df: pd.DataFrame, des: Design, y_arr: np.ndarray, target: float, pt: float = 0.05) -> dict:
    """Strict equal-capacity JKn evaluator for an arbitrary binary outcome y_arr (e.g. LSM > 15.0 kPa)."""
    y = np.asarray(y_arr, float)
    w0 = des.w
    w_tot = float(w0.sum())
    R = des.rep.shape[1]
    odds = pt / (1.0 - pt)
    prev0 = float((w0 * y).sum() / w_tot)
    out = {"prevalence": prev0, "cases_unweighted": int(y.sum()), "n": int(len(df)), "df": int(des.df)}
    rep_store = {}
    for nm, col in SCORES.items():
        s = df[col].to_numpy(float)
        ind0, thr0, ref0 = exact_capacity_indicator(s, w0, target)
        wy = float((w0 * y).sum())
        wn = float((w0 * (1.0 - y)).sum())
        wpos = float((w0 * ind0).sum())
        sens0 = float((w0 * ind0 * y).sum() / wy)
        spec0 = float((w0 * (1.0 - ind0) * (1.0 - y)).sum() / wn)
        ppv0 = float((w0 * ind0 * y).sum() / wpos)
        npv0 = float((w0 * (1.0 - ind0) * (1.0 - y)).sum() / (w_tot - wpos))
        det0 = float((w0 * ind0 * y).sum() / w_tot * 1000.0)
        miss0 = float((w0 * (1.0 - ind0) * y).sum() / w_tot * 1000.0)
        nb0 = float((w0 * ind0 * y).sum() / w_tot - (w0 * ind0 * (1.0 - y)).sum() / w_tot * odds)

        s_r, sp_r, ppv_r, npv_r, det_r, miss_r, nb_r = (np.zeros(R) for _ in range(7))
        for r in range(R):
            wr = des.rep[:, r]
            wt_r = float(wr.sum())
            ind_r, _, _ = exact_capacity_indicator(s, wr, target)
            wy_r = float((wr * y).sum())
            wn_r = float((wr * (1.0 - y)).sum())
            wp_r = float((wr * ind_r).sum())
            s_r[r] = float((wr * ind_r * y).sum() / wy_r) if wy_r > 0 else np.nan
            sp_r[r] = float((wr * (1.0 - ind_r) * (1.0 - y)).sum() / wn_r) if wn_r > 0 else np.nan
            ppv_r[r] = float((wr * ind_r * y).sum() / wp_r) if wp_r > 0 else np.nan
            npv_r[r] = float((wr * (1.0 - ind_r) * (1.0 - y)).sum() / (wt_r - wp_r)) if (wt_r - wp_r) > 0 else np.nan
            det_r[r] = float((wr * ind_r * y).sum() / wt_r * 1000.0)
            miss_r[r] = float((wr * (1.0 - ind_r) * y).sum() / wt_r * 1000.0)
            nb_r[r] = float((wr * ind_r * y).sum() / wt_r - (wr * ind_r * (1.0 - y)).sum() / wt_r * odds)

        rep_store[nm] = {"sens": (sens0, s_r), "det": (det0, det_r), "nb": (nb0, nb_r)}
        out[nm] = {
            "threshold": float(thr0),
            "realized_referral_rate": float(ref0),
            "sensitivity": ci_pack(des, sens0, s_r),
            "specificity": ci_pack(des, spec0, sp_r),
            "ppv": ci_pack(des, ppv0, ppv_r),
            "npv": ci_pack(des, npv0, npv_r),
            "detected_per_1000": ci_pack(des, det0, det_r),
            "missed_per_1000": ci_pack(des, miss0, miss_r),
            "net_benefit_pt_0.05": ci_pack(des, nb0, nb_r, null=0.0),
        }
    diffs = {}
    for a, b in [("SAFE", "FIB-4"), ("NFS", "FIB-4"), ("NFS", "SAFE"), ("APRI", "FIB-4")]:
        for mkey, label in [("sens", "sensitivity_diff"), ("det", "extra_detected_per_1000"), ("nb", "net_benefit_diff")]:
            e0 = rep_store[a][mkey][0] - rep_store[b][mkey][0]
            er = rep_store[a][mkey][1] - rep_store[b][mkey][1]
            diffs[f"{a}_minus_{b}_{label}"] = ci_pack(des, e0, er, null=0.0)
    out["contrasts"] = diffs
    return out


def satterthwaite_two_sample(e1: float, se1: float, df1: int, e2: float, se2: float, df2: int) -> dict:
    diff = e2 - e1
    v1, v2 = se1 ** 2, se2 ** 2
    var = v1 + v2
    se = float(np.sqrt(var))
    df_satt = float((var ** 2) / ((v1 ** 2) / df1 + (v2 ** 2) / df2))
    tcrit = float(scipy_stats.t.ppf(0.975, df_satt))
    p_t = float(2.0 * scipy_stats.t.sf(abs(diff / se), df_satt))
    p_z = float(2.0 * scipy_stats.norm.sf(abs(diff / se)))
    return {
        "diff": float(diff),
        "se": se,
        "df_satterthwaite": df_satt,
        "lo_t": float(diff - tcrit * se),
        "hi_t": float(diff + tcrit * se),
        "p_satterthwaite_t": p_t,
        "p_normal_z": p_z,
    }


def main():
    D = load_vcte()
    A = D[D["analytic_primary"]].copy().reset_index(drop=True)
    val = A[A["cycle"] == "2021-2023"].copy().reset_index(drop=True)
    dev = A[A["cycle"] == "2017-2020"].copy().reset_index(drop=True)

    assert len(A) == 11540 and len(dev) == 6826 and len(val) == 4714

    des_val_ph = Design(val["w_lab"].to_numpy(float), val["stratum"].to_numpy(), val["SDMVPSU"].to_numpy())
    des_dev = Design(dev["w_lab"].to_numpy(float), dev["stratum"].to_numpy(), dev["SDMVPSU"].to_numpy())
    w_pool = A["w_lab"].to_numpy(float) * A["cycle"].map({"2017-2020": 3.2, "2021-2023": 2.0}).to_numpy(float) / 5.2
    des_pool = Design(w_pool, A["stratum"].to_numpy(), A["SDMVPSU"].to_numpy())

    out = {}

    # -------------------------------------------------------------------------
    # 1. Pre-VCTE EHR At-Risk Cohort & Confirmed MASLD Subgroup (Strict 20% & 25%)
    # -------------------------------------------------------------------------
    m_ehr = (
        val["t2dm"] | (val["BMXBMI"] >= 30.0) | (val["n_cmrf"] >= 2)
        | (val["LBXSASSI"] > 30.0) | (val["LBXSATSI"] > 30.0)
        | val["alc_cat"].isin(["moderate", "heavy"]) | val["viral"]
    ).to_numpy()
    assert int(m_ehr.sum()) == 3709, f"Expected 3709, got {int(m_ehr.sum())}"
    assert int((m_ehr & (val["lsm15"] == 1)).sum()) == 134

    val_ehr = val[m_ehr].reset_index(drop=True)
    des_ehr = des_val_ph.subset(m_ehr)
    ehr_pop_share = wprop(des_val_ph, m_ehr.astype(float))
    ehr_lsm15_capture_w = wprop(des_val_ph, m_ehr.astype(float), (val["lsm15"] == 1).to_numpy())
    ehr_lsm12_capture_w = wprop(des_val_ph, m_ehr.astype(float), (val["lsm12"] == 1).to_numpy())

    m_masld_val = (val["etiology"] == "MASLD").to_numpy()
    val_masld = val[m_masld_val].reset_index(drop=True)
    des_masld_val = des_val_ph.subset(m_masld_val)

    m_masld_pool = (A["etiology"] == "MASLD").to_numpy()
    pool_masld = A[m_masld_pool].reset_index(drop=True)
    des_masld_pool = des_pool.subset(m_masld_pool)

    out["ehr_at_risk_and_masld"] = {
        "ehr_at_risk_2021_2023_wtph2yr": {
            "definition": "T2DM, BMI >=30 kg/m2, >=2 non-fasting CMRFs, AST >30 U/L, ALT >30 U/L, moderate/heavy alcohol, or active viral hepatitis",
            "n": int(len(val_ehr)),
            "n_total_val": int(len(val)),
            "unweighted_share_pct": float(len(val_ehr) / len(val) * 100.0),
            "weighted_pop_share": {k: v for k, v in ehr_pop_share.items() if k != "reps"},
            "lsm12_captured_unweighted": int((m_ehr & (val["lsm12"] == 1)).sum()),
            "lsm12_total_unweighted": int(val["lsm12"].sum()),
            "lsm12_captured_weighted": {k: v for k, v in ehr_lsm12_capture_w.items() if k != "reps"},
            "lsm15_captured_unweighted": int((m_ehr & (val["lsm15"] == 1)).sum()),
            "lsm15_total_unweighted": int(val["lsm15"].sum()),
            "lsm15_captured_weighted": {k: v for k, v in ehr_lsm15_capture_w.items() if k != "reps"},
            "auroc_lsm12": domain_auroc_block(val_ehr, des_ehr, "lsm12"),
            "auroc_lsm15": domain_auroc_block(val_ehr, des_ehr, "lsm15"),
            "strict_20pct": eval_capacity_block(val_ehr, des_ehr, 0.20),
            "strict_25pct": eval_capacity_block(val_ehr, des_ehr, 0.25),
        },
        "confirmed_masld_2021_2023_wtph2yr": {
            "n": int(len(val_masld)),
            "auroc_lsm12": domain_auroc_block(val_masld, des_masld_val, "lsm12"),
            "auroc_lsm15": domain_auroc_block(val_masld, des_masld_val, "lsm15"),
            "strict_20pct": eval_capacity_block(val_masld, des_masld_val, 0.20),
            "strict_25pct": eval_capacity_block(val_masld, des_masld_val, 0.25),
        },
        "confirmed_masld_pooled_2017_2023": {
            "n": int(len(pool_masld)),
            "auroc_lsm12": domain_auroc_block(pool_masld, des_masld_pool, "lsm12"),
            "auroc_lsm15": domain_auroc_block(pool_masld, des_masld_pool, "lsm15"),
            "strict_20pct": eval_capacity_block(pool_masld, des_masld_pool, 0.20),
            "strict_25pct": eval_capacity_block(pool_masld, des_masld_pool, 0.25),
        },
    }

    # -------------------------------------------------------------------------
    # 2. M-Probe vs XL-Probe Stratified Strict 20.00% Equal-Capacity JKn Audit
    # -------------------------------------------------------------------------
    probe_out = {}
    for scope, df_sc, des_sc in [("pooled_2017_2023", A, des_pool), ("val_2021_2023_wtph2yr", val, des_val_ph)]:
        probe_out[scope] = {}
        for plab, pmask in [("M_probe", (~df_sc["probe_xl"]).to_numpy()), ("XL_probe", df_sc["probe_xl"].to_numpy())]:
            sub_df = df_sc[pmask].reset_index(drop=True)
            sub_des = des_sc.subset(pmask)
            # Also published rule FNR inside probe for FIB-4 >=1.30, SAFE >=0, NFS >=-1.455
            pub_fnr = {}
            for ep in ["lsm12", "lsm15"]:
                dis = (sub_df[ep] == 1).to_numpy()
                pub_fnr[ep] = {}
                for rlab, rflag in [
                    ("FIB-4 >=1.30", (sub_df["fib4"] >= 1.30).to_numpy()),
                    ("SAFE >=0", (sub_df["safe"] >= 0.0).to_numpy()),
                    ("NFS >=-1.455", (sub_df["nfs"] >= -1.455).to_numpy()),
                ]:
                    se_d = wprop(sub_des, rflag.astype(float), dis)
                    fnr_est = 1.0 - se_d["est"]
                    pub_fnr[ep][rlab] = {
                        "fnr_est": float(fnr_est),
                        "fnr_lo": float(1.0 - se_d["hi"]),
                        "fnr_hi": float(1.0 - se_d["lo"]),
                        "se": float(se_d["se"]),
                        "n_cases": int(se_d["n"]),
                    }
            probe_out[scope][plab] = {
                "n": int(len(sub_df)),
                "auroc_lsm12": domain_auroc_block(sub_df, sub_des, "lsm12"),
                "auroc_lsm15": domain_auroc_block(sub_df, sub_des, "lsm15"),
                "published_fnr": pub_fnr,
                "strict_20pct": eval_capacity_block(sub_df, sub_des, 0.20),
            }
    out["probe_stratified_strict20"] = probe_out

    # -------------------------------------------------------------------------
    # 3. 2021-2023 WTPH2YR DCA Curves (pt = 1% to 10%) with 95% JKn Confidence Bands
    # -------------------------------------------------------------------------
    pt_grid_1_10 = [round(0.01 * k, 2) for k in range(1, 11)]
    R_val = des_val_ph.rep.shape[1]
    w0 = des_val_ph.w
    wtot0 = float(w0.sum())

    # Precompute strict 20% replicate indicators on 2021-2023 WTPH2YR for FIB-4, SAFE, NFS
    ind20_val = {}
    for nm, col in [("FIB-4", "fib4"), ("SAFE", "safe"), ("NFS", "nfs")]:
        s = val[col].to_numpy(float)
        i0, _, _ = exact_capacity_indicator(s, w0, 0.20)
        ir = np.zeros((len(val), R_val), float)
        for r in range(R_val):
            ir[:, r], _, _ = exact_capacity_indicator(s, des_val_ph.rep[:, r], 0.20)
        ind20_val[nm] = (i0, ir)

    age_adj_v = np.where(val["age"] >= 65, val["fib4"] >= 2.0, val["fib4"] >= 1.30)
    pub_rules_val = {
        "FIB-4 >=1.30": (val["fib4"] >= 1.30).to_numpy(float),
        "FIB-4 age-adjusted": age_adj_v.astype(float),
        "Age-adj FIB-4 or SAFE >=100": (age_adj_v | (val["safe"] >= 100.0)).astype(float),
        "SAFE >=0": (val["safe"] >= 0.0).to_numpy(float),
        "NFS >=-1.455": (val["nfs"] >= -1.455).to_numpy(float),
    }

    dca_jkn = {"pt_grid": pt_grid_1_10, "endpoints": {}}
    for ycol in ["lsm12", "lsm15"]:
        y = (val[ycol] == 1).to_numpy(float)
        ep_out = {}

        def nb_series(ind0_arr, indr_mat):
            pts = []
            for pt in pt_grid_1_10:
                odds = pt / (1.0 - pt)
                tp0 = float((w0 * ind0_arr * y).sum() / wtot0)
                fp0 = float((w0 * ind0_arr * (1.0 - y)).sum() / wtot0)
                est = (tp0 - fp0 * odds) * 1000.0
                reps = np.zeros(R_val)
                for r in range(R_val):
                    wr = des_val_ph.rep[:, r]
                    wtr = float(wr.sum())
                    ir_r = indr_mat if indr_mat.ndim == 1 else indr_mat[:, r]
                    reps[r] = (float((wr * ir_r * y).sum() / wtr) - float((wr * ir_r * (1.0 - y)).sum() / wtr) * odds) * 1000.0
                pts.append({"pt": pt, **ci_pack(des_val_ph, est, reps)})
            return pts

        for rname, rarr in pub_rules_val.items():
            ep_out[rname] = nb_series(rarr, rarr)
        for nm in ["FIB-4", "SAFE", "NFS"]:
            ep_out[f"{nm} (strict 20% cap)"] = nb_series(ind20_val[nm][0], ind20_val[nm][1])
        ones = np.ones(len(val), float)
        ep_out["Refer all"] = nb_series(ones, ones)
        ep_out["Refer none"] = [{"pt": pt, "est": 0.0, "se": 0.0, "lo": 0.0, "hi": 0.0} for pt in pt_grid_1_10]
        dca_jkn["endpoints"][ycol] = ep_out
    out["dca_1_to_10_jkn_bands"] = dca_jkn

    # -------------------------------------------------------------------------
    # 4. Table S2 Satterthwaite Design-df t-tests vs Normal Approximation
    # -------------------------------------------------------------------------
    m12 = json.loads((RES / "module12_results.json").read_text(encoding="utf-8"))
    V = D[D["age"] >= 20].reset_index(drop=True)
    vd_17 = Design(V[V["cycle"] == "2017-2020"]["w_mec"].to_numpy(float),
                   V[V["cycle"] == "2017-2020"]["stratum"].to_numpy(),
                   V[V["cycle"] == "2017-2020"]["SDMVPSU"].to_numpy())
    vd_21 = Design(V[V["cycle"] == "2021-2023"]["w_mec"].to_numpy(float),
                   V[V["cycle"] == "2021-2023"]["stratum"].to_numpy(),
                   V[V["cycle"] == "2021-2023"]["SDMVPSU"].to_numpy())
    s2_out = {"df_2017_2020": int(vd_17.df), "df_2021_2023": int(vd_21.df), "metrics": {}}
    for k, val_m in m12["drift_vcte_only"]["estimates"].items():
        c1, c2 = val_m["2017-2020"], val_m["2021-2023"]
        st = satterthwaite_two_sample(c1["est"], c1["se"], int(vd_17.df), c2["est"], c2["se"], int(vd_21.df))
        s2_out["metrics"][k] = {
            "pre_2017_2020": c1,
            "post_2021_2023": c2,
            "relative_change": float(val_m["relative_change"]),
            **st,
        }
    out["table_s2_satterthwaite_drift"] = s2_out

    # -------------------------------------------------------------------------
    # 5. Strict Baveno VII LSM > 15.0 kPa Sensitivity (2021-2023 & Pooled)
    # -------------------------------------------------------------------------
    y_gt15_val = (val["lsm"] > 15.0).to_numpy(float)
    y_gt15_pool = (A["lsm"] > 15.0).to_numpy(float)
    assert int(y_gt15_val.sum()) == 132 and int((val["lsm"] == 15.0).sum()) == 4
    out["strict_baveno_gt15"] = {
        "val_2021_2023_wtph2yr": {
            "n_boundary_eq15": int((val["lsm"] == 15.0).sum()),
            "strict_20pct": eval_capacity_custom_y(val, des_val_ph, y_gt15_val, 0.20),
            "auroc": {
                nm: {k: v for k, v in wauc(des_val_ph, val[col].to_numpy(float), y_gt15_val == 1).items() if k != "reps"}
                for nm, col in SCORES.items()
            },
        },
        "pooled_2017_2023": {
            "n_boundary_eq15": int((A["lsm"] == 15.0).sum()),
            "strict_20pct": eval_capacity_custom_y(A, des_pool, y_gt15_pool, 0.20),
        },
    }

    # -------------------------------------------------------------------------
    # 6. Missing-Alcohol Bounds Sensitivity (0%, 25%, 50%, 100% assigned to low alcohol)
    # -------------------------------------------------------------------------
    # Unrecorded SLD adults eligible for MASLD if low alcohol: etiology == 'SLD, alcohol unrecorded' & any_cmrf & ~viral
    # Verify whether all 'SLD, alcohol unrecorded' have any_cmrf & ~viral
    unrec_dev = ((dev["etiology"] == "SLD, alcohol unrecorded") & dev["any_cmrf"] & (~dev["viral"])).to_numpy(float)
    unrec_val = ((val["etiology"] == "SLD, alcohol unrecorded") & val["any_cmrf"] & (~val["viral"])).to_numpy(float)
    base_masld_dev = (dev["etiology"] == "MASLD").to_numpy(float)
    base_masld_val = (val["etiology"] == "MASLD").to_numpy(float)

    alc_bounds = {
        "n_sld_unrec_2017_2020": int((dev["etiology"] == "SLD, alcohol unrecorded").sum()),
        "n_sld_unrec_cmrf_2017_2020": int(unrec_dev.sum()),
        "n_sld_unrec_2021_2023": int((val["etiology"] == "SLD, alcohol unrecorded").sum()),
        "n_sld_unrec_cmrf_2021_2023": int(unrec_val.sum()),
        "alcohol_missing_weighted_2017_2020": {k: v for k, v in wprop(des_dev, (dev["alc_cat"] == "missing").to_numpy(float)).items() if k != "reps"},
        "alcohol_missing_weighted_2021_2023": {k: v for k, v in wprop(des_val_ph, (val["alc_cat"] == "missing").to_numpy(float)).items() if k != "reps"},
        "scenarios": {},
    }
    for frac_low in [0.0, 0.25, 0.50, 1.0]:
        key = f"low_alc_frac_{int(frac_low * 100)}pct"
        # Expected fractional membership in MASLD: base + frac_low * unrec
        y_m_dev = base_masld_dev + frac_low * unrec_dev
        y_m_val = base_masld_val + frac_low * unrec_val
        p_d = float((des_dev.w * y_m_dev).sum() / des_dev.w.sum())
        pr_d = (des_dev.rep.T @ y_m_dev) / des_dev.rep.sum(axis=0)
        ci_d = ci_pack(des_dev, p_d, pr_d)
        p_v = float((des_val_ph.w * y_m_val).sum() / des_val_ph.w.sum())
        pr_v = (des_val_ph.rep.T @ y_m_val) / des_val_ph.rep.sum(axis=0)
        ci_v = ci_pack(des_val_ph, p_v, pr_v)
        st_diff = satterthwaite_two_sample(p_d, ci_d["se"], int(des_dev.df), p_v, ci_v["se"], int(des_val_ph.df))

        # Strict 20.00% equal-capacity SAFE vs FIB-4 inside this MASLD attribution fraction in 2021-2023 WTPH2YR
        # Effective domain weight = w * y_m_val
        w_dom0 = des_val_ph.w * y_m_val
        keep = w_dom0 > 0
        des_dom = object.__new__(Design)
        des_dom.w = w_dom0[keep]
        des_dom.rep = (des_val_ph.rep * y_m_val[:, None])[keep]
        des_dom.coef = des_val_ph.coef
        des_dom.df = des_val_ph.df
        des_dom.strata = des_val_ph.strata[keep]
        df_dom = val[keep].reset_index(drop=True)
        sc_20 = eval_capacity_block(df_dom, des_dom, 0.20)

        alc_bounds["scenarios"][key] = {
            "frac_low": frac_low,
            "masld_prev_2017_2020": ci_d,
            "masld_prev_2021_2023": ci_v,
            "cycle_diff_satterthwaite": st_diff,
            "val_2021_2023_strict20_lsm12_safe_vs_fib4": {
                "safe_sens": sc_20["lsm12"]["SAFE"]["sensitivity"],
                "fib4_sens": sc_20["lsm12"]["FIB-4"]["sensitivity"],
                "dsens": sc_20["lsm12"]["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"],
                "extra_per_1000": sc_20["lsm12"]["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"],
            },
            "val_2021_2023_strict20_lsm15_safe_vs_fib4": {
                "safe_sens": sc_20["lsm15"]["SAFE"]["sensitivity"],
                "fib4_sens": sc_20["lsm15"]["FIB-4"]["sensitivity"],
                "dsens": sc_20["lsm15"]["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"],
                "extra_per_1000": sc_20["lsm15"]["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"],
            },
        }
    out["missing_alcohol_bounds"] = alc_bounds

    # -------------------------------------------------------------------------
    # 7. Fairness Expansion: Published NFS >= -1.455 EOD (Pooled N=11,540, LSM >=15)
    # -------------------------------------------------------------------------
    y15_pool = (A["lsm15"] == 1).to_numpy()
    nfs_pub = (A["nfs"] >= -1.455).to_numpy(float)
    dims = {
        "BMI": ("bmi_cat", ["<25", "25-29.9", "30-34.9", ">=35"]),
        "Age": ("age_grp", ["<35", "35-64", ">=65"]),
        "Type 2 diabetes": ("t2dm", [True, False]),
        "Race/ethnicity": ("race4", ["Non-Hispanic White", "Non-Hispanic Black", "Hispanic", "Non-Hispanic Asian", "Other/Multiracial"]),
        "Probe": ("probe_xl", [False, True]),
    }
    R_pool = des_pool.rep.shape[1]
    nfs_eod_out = {}
    for dname, (col, levs) in dims.items():
        d_ent = {"strata": {}}
        rel_sens = []
        for lv in levs:
            m = (A[col] == lv).to_numpy()
            n_pos = int((m & y15_pool).sum())
            lv_key = ("XL" if lv else "M") if dname == "Probe" else (("Yes" if lv else "No") if dname == "Type 2 diabetes" else str(lv))
            se_d = wprop(des_pool, nfs_pub, m & y15_pool)
            d_ent["strata"][lv_key] = {
                "n": int(m.sum()), "n_pos": n_pos,
                "fnr_est": float(1.0 - se_d["est"]),
                "fnr_lo": float(1.0 - se_d["hi"]),
                "fnr_hi": float(1.0 - se_d["lo"]),
            }
            if n_pos >= 30:
                rel_sens.append((se_d["est"], se_d["reps"]))
        if len(rel_sens) >= 2:
            eod0 = max(x[0] for x in rel_sens) - min(x[0] for x in rel_sens)
            eodr = np.array([max(x[1][r] for x in rel_sens) - min(x[1][r] for x in rel_sens) for r in range(R_pool)])
            d_ent["eod_ge30_cases"] = ci_pack(des_pool, eod0, eodr)
        nfs_eod_out[dname] = d_ent
    out["fairness_published_nfs_eod"] = nfs_eod_out

    out_path = RES / "clinical_cohort_probe_dca_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    # Print comprehensive verification summary
    print("\n=== 1. PRE-VCTE EHR AT-RISK (2021-2023 WTPH2YR, n=3,709) ===")
    ehr = out["ehr_at_risk_and_masld"]["ehr_at_risk_2021_2023_wtph2yr"]
    print(f"  Pop share: {ehr['weighted_pop_share']['est']*100:.1f}% | cACLD capture: {ehr['lsm15_captured_unweighted']}/{ehr['lsm15_total_unweighted']} ({ehr['lsm15_captured_weighted']['est']*100:.1f}% weighted)")
    for bname in ["strict_20pct", "strict_25pct"]:
        for ep in ["lsm12", "lsm15"]:
            blk = ehr[bname][ep]
            cs = blk["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]
            es = blk["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]
            cn = blk["contrasts"]["NFS_minus_FIB-4_sensitivity_diff"]
            en = blk["contrasts"]["NFS_minus_FIB-4_extra_detected_per_1000"]
            ns = blk["contrasts"]["NFS_minus_SAFE_sensitivity_diff"]
            print(f"  EHR {bname} {ep}: FIB4={blk['FIB-4']['sensitivity']['est']*100:.2f}%, SAFE={blk['SAFE']['sensitivity']['est']*100:.2f}%, NFS={blk['NFS']['sensitivity']['est']*100:.2f}% | "
                  f"SAFE-F4={cs['est']*100:+.2f}pp (P={cs['p']:.4g}), {es['est']:+.2f}/1000 (P={es['p']:.4g}) | "
                  f"NFS-F4={cn['est']*100:+.2f}pp (P={cn['p']:.4g}), {en['est']:+.2f}/1000 (P={en['p']:.4g}) | NFS-SAFE P={ns['p']:.3f}")

    print("\n=== 1b. CONFIRMED MASLD ===")
    for mk in ["confirmed_masld_2021_2023_wtph2yr", "confirmed_masld_pooled_2017_2023"]:
        mb = out["ehr_at_risk_and_masld"][mk]
        for bname in ["strict_20pct", "strict_25pct"]:
            for ep in ["lsm12", "lsm15"]:
                blk = mb[bname][ep]
                cs = blk["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]
                es = blk["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]
                cn = blk["contrasts"]["NFS_minus_FIB-4_sensitivity_diff"]
                en = blk["contrasts"]["NFS_minus_FIB-4_extra_detected_per_1000"]
                print(f"  {mk} (n={mb['n']}) {bname} {ep}: FIB4={blk['FIB-4']['sensitivity']['est']*100:.2f}%, SAFE={blk['SAFE']['sensitivity']['est']*100:.2f}%, NFS={blk['NFS']['sensitivity']['est']*100:.2f}% | "
                      f"SAFE-F4={cs['est']*100:+.2f}pp (P={cs['p']:.4g}), {es['est']:+.2f}/1000 (P={es['p']:.4g}) | "
                      f"NFS-F4={cn['est']*100:+.2f}pp (P={cn['p']:.4g}), {en['est']:+.2f}/1000 (P={en['p']:.4g})")

    print("\n=== 2. PROBE-STRATIFIED STRICT 20.00% ===")
    for sc in ["pooled_2017_2023", "val_2021_2023_wtph2yr"]:
        for pl in ["M_probe", "XL_probe"]:
            pb = out["probe_stratified_strict20"][sc][pl]
            for ep in ["lsm12", "lsm15"]:
                blk = pb["strict_20pct"][ep]
                cs = blk["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]
                es = blk["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]
                cn = blk["contrasts"]["NFS_minus_FIB-4_sensitivity_diff"]
                en = blk["contrasts"]["NFS_minus_FIB-4_extra_detected_per_1000"]
                print(f"  {sc} {pl} (n={pb['n']}, cases={blk['cases_unweighted']}) {ep}: "
                      f"FIB4={blk['FIB-4']['sensitivity']['est']*100:.2f}%, SAFE={blk['SAFE']['sensitivity']['est']*100:.2f}%, NFS={blk['NFS']['sensitivity']['est']*100:.2f}% | "
                      f"SAFE-F4={cs['est']*100:+.2f}pp ({cs['lo']*100:.2f} to {cs['hi']*100:.2f}, P={cs['p']:.4g}), {es['est']:+.2f}/1000 ({es['lo']:.2f} to {es['hi']:.2f}, P={es['p']:.4g}) | "
                      f"NFS-F4={cn['est']*100:+.2f}pp (P={cn['p']:.4g}), {en['est']:+.2f}/1000 (P={en['p']:.4g})")

    print("\n=== 4. TABLE S2 SATTERTHWAITE VS NORMAL P ===")
    for k, v in out["table_s2_satterthwaite_drift"]["metrics"].items():
        print(f"  {k:16s}: df={v['df_satterthwaite']:.1f}, P_t={v['p_satterthwaite_t']:.4f}, P_z={v['p_normal_z']:.4f}")

    print("\n=== 5. STRICT BAVENO VII LSM > 15.0 kPa ===")
    for sc in ["val_2021_2023_wtph2yr", "pooled_2017_2023"]:
        blk = out["strict_baveno_gt15"][sc]["strict_20pct"]
        cs = blk["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]
        es = blk["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]
        cn = blk["contrasts"]["NFS_minus_FIB-4_sensitivity_diff"]
        en = blk["contrasts"]["NFS_minus_FIB-4_extra_detected_per_1000"]
        ns = blk["contrasts"]["NFS_minus_SAFE_sensitivity_diff"]
        print(f"  {sc} (cases={blk['cases_unweighted']}): FIB4={blk['FIB-4']['sensitivity']['est']*100:.2f}%, SAFE={blk['SAFE']['sensitivity']['est']*100:.2f}%, NFS={blk['NFS']['sensitivity']['est']*100:.2f}% | "
              f"SAFE-F4={cs['est']*100:+.2f}pp (P={cs['p']:.4g}), {es['est']:+.2f}/1000 (P={es['p']:.4g}) | "
              f"NFS-F4={cn['est']*100:+.2f}pp (P={cn['p']:.4g}), {en['est']:+.2f}/1000 (P={en['p']:.4g}) | NFS-SAFE P={ns['p']:.3f}")

    print("\n=== 6. MISSING ALCOHOL BOUNDS ===")
    for k, sv in out["missing_alcohol_bounds"]["scenarios"].items():
        d12 = sv["val_2021_2023_strict20_lsm12_safe_vs_fib4"]
        d15 = sv["val_2021_2023_strict20_lsm15_safe_vs_fib4"]
        print(f"  {k:18s}: MASLD 17-20={sv['masld_prev_2017_2020']['est']*100:.2f}% -> 21-23={sv['masld_prev_2021_2023']['est']*100:.2f}% "
              f"(diff={sv['cycle_diff_satterthwaite']['diff']*100:+.2f}pp, P_t={sv['cycle_diff_satterthwaite']['p_satterthwaite_t']:.4g}) | "
              f"LSM12 SAFE-F4={d12['dsens']['est']*100:+.2f}pp (+{d12['extra_per_1000']['est']:.2f}/1000, P={d12['dsens']['p']:.4g}) | "
              f"LSM15 SAFE-F4={d15['dsens']['est']*100:+.2f}pp (+{d15['extra_per_1000']['est']:.2f}/1000, P={d15['dsens']['p']:.4g})")

    print("\n=== 7. PUBLISHED NFS EOD ===")
    for dname, dv in out["fairness_published_nfs_eod"].items():
        e = dv["eod_ge30_cases"]
        print(f"  {dname:16s}: {e['est']*100:.1f}pp ({max(0,e['lo'])*100:.1f}-{e['hi']*100:.1f})")


if __name__ == "__main__":
    main()
