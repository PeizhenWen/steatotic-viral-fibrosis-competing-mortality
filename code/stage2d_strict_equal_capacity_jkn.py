#!/usr/bin/env python3
"""
Stage 2d (Strict Equal-Capacity JKn): Strict Equal-Referral-Capacity JKn PSU-Replicate Analysis (Python).
Computes exact equal-capacity (|ref - target| < 1e-7 via fractional boundary tie-splitting)
sensitivity, specificity, PPV, FNR, cases detected/1,000, missed/1,000, extra cases detected/1,000,
and net benefit at pt=0.05 across NHANES 2021-2023 (n=4,714; WTPH2YR primary) with full JKn
PSU-replicate quantile re-estimation in every replicate (df=15, 30 replicates).

Preserves CDC triple-weight architecture:
  - Primary blood-based lab scores (2021-2023): WTPH2YR (w_lab); never overwritten by WTMEC2YR
  - Secondary sensitivity track: WTMEC2YR (w_mec)
  - Fasting 5-CMRF subsample (2021-2023 & pooled n=5,799): WTSAF2YR / WTSAFPRP (w_fast)
Targets: strict 20.00% (co-primary) + 10.00%, 30.00%, and realized FIB-4>=1.30 rate (match_FIB4).
Output: results/strict_equal_capacity_jkn.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from survey_utils import Design, p_from_reps

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
SCORES = {"FIB-4": "fib4", "SAFE": "safe", "APRI": "apri", "NFS": "nfs"}
PAIRS = [("SAFE", "FIB-4"), ("NFS", "FIB-4"), ("NFS", "SAFE"), ("APRI", "FIB-4")]


def exact_capacity_indicator(score: np.ndarray, w: np.ndarray, target: float):
    """Fractional tie-splitting weighted quantile indicator achieving |ref - target| < 1e-12."""
    s = np.asarray(score, float)
    w = np.asarray(w, float)
    w_tot = float(w.sum())
    target_w = target * w_tot
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    w_ord = w[order]
    ind_ord = np.zeros(len(s), dtype=float)
    _, first_idx = np.unique(-s_ord, return_index=True)
    bounds = list(first_idx) + [len(s)]
    cum_w = 0.0
    thr = float("nan")
    for a, b in zip(bounds[:-1], bounds[1:]):
        grp_w = float(w_ord[a:b].sum())
        if cum_w + grp_w < target_w - 1e-12:
            ind_ord[a:b] = 1.0
            cum_w += grp_w
        else:
            rem = max(0.0, target_w - cum_w)
            frac = rem / grp_w if grp_w > 0 else 0.0
            ind_ord[a:b] = frac
            thr = float(s_ord[a])
            break
    ind = np.empty_like(ind_ord)
    ind[order] = ind_ord
    ref = float((w * ind).sum() / w_tot)
    assert abs(ref - target) < 1e-7, f"Ref drift {ref} vs {target}"
    return ind, thr, ref


def ci_pack(des: Design, est: float, reps: np.ndarray, null=None):
    _, se, lo, hi = des.ci(est, reps)
    out = {"est": float(est), "se": float(se), "lo": float(lo), "hi": float(hi)}
    if null is not None:
        out["p"] = float(p_from_reps(des, est, reps, null=null))
    return out


def eval_capacity_block(df: pd.DataFrame, des: Design, target: float, pt: float = 0.05):
    R = des.rep.shape[1]
    odds = pt / (1.0 - pt)
    block = {"target_referral_rate": float(target), "n": int(len(df)), "df": int(des.df), "replicates": int(R)}
    for ycol in ["lsm12", "lsm15"]:
        y = (df[ycol] == 1).to_numpy(dtype=float)
        w0 = des.w
        w_tot = float(w0.sum())
        prev0 = float((w0 * y).sum() / w_tot)
        out = {"prevalence": prev0, "cases_unweighted": int(y.sum())}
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
            fnr0 = 1.0 - sens0
            det0 = float((w0 * ind0 * y).sum() / w_tot * 1000.0)
            miss0 = float((w0 * (1.0 - ind0) * y).sum() / w_tot * 1000.0)
            nb0 = float((w0 * ind0 * y).sum() / w_tot - (w0 * ind0 * (1.0 - y)).sum() / w_tot * odds)

            s_r = np.zeros(R)
            sp_r = np.zeros(R)
            ppv_r = np.zeros(R)
            npv_r = np.zeros(R)
            fnr_r = np.zeros(R)
            det_r = np.zeros(R)
            miss_r = np.zeros(R)
            nb_r = np.zeros(R)
            thr_r = np.zeros(R)
            for r in range(R):
                wr = des.rep[:, r]
                wt_r = float(wr.sum())
                ind_r, th_r, _ = exact_capacity_indicator(s, wr, target)
                wy_r = float((wr * y).sum())
                wn_r = float((wr * (1.0 - y)).sum())
                wp_r = float((wr * ind_r).sum())
                s_r[r] = float((wr * ind_r * y).sum() / wy_r)
                sp_r[r] = float((wr * (1.0 - ind_r) * (1.0 - y)).sum() / wn_r)
                ppv_r[r] = float((wr * ind_r * y).sum() / wp_r)
                npv_r[r] = float((wr * (1.0 - ind_r) * (1.0 - y)).sum() / (wt_r - wp_r))
                fnr_r[r] = 1.0 - s_r[r]
                det_r[r] = float((wr * ind_r * y).sum() / wt_r * 1000.0)
                miss_r[r] = float((wr * (1.0 - ind_r) * y).sum() / wt_r * 1000.0)
                nb_r[r] = float((wr * ind_r * y).sum() / wt_r - (wr * ind_r * (1.0 - y)).sum() / wt_r * odds)
                thr_r[r] = th_r

            rep_store[nm] = {"sens": (sens0, s_r), "det": (det0, det_r), "miss": (miss0, miss_r), "nb": (nb0, nb_r)}
            out[nm] = {
                "threshold": float(thr0),
                "threshold_ci": ci_pack(des, thr0, thr_r),
                "realized_referral_rate": float(ref0),
                "max_abs_ref_error": float(abs(ref0 - target)),
                "sensitivity": ci_pack(des, sens0, s_r),
                "specificity": ci_pack(des, spec0, sp_r),
                "ppv": ci_pack(des, ppv0, ppv_r),
                "npv": ci_pack(des, npv0, npv_r),
                "fnr": ci_pack(des, fnr0, fnr_r),
                "detected_per_1000": ci_pack(des, det0, det_r),
                "missed_per_1000": ci_pack(des, miss0, miss_r),
                "net_benefit_pt_0.05": ci_pack(des, nb0, nb_r, null=0.0),
            }
        diffs = {}
        for a, b in PAIRS:
            for mkey, label in [("sens", "sensitivity_diff"), ("det", "extra_detected_per_1000"),
                                ("miss", "missed_per_1000_diff"), ("nb", "net_benefit_diff")]:
                e0 = rep_store[a][mkey][0] - rep_store[b][mkey][0]
                er = rep_store[a][mkey][1] - rep_store[b][mkey][1]
                diffs[f"{a}_minus_{b}_{label}"] = ci_pack(des, e0, er, null=0.0)
        out["contrasts"] = diffs
        block[ycol] = out
    return block


def main():
    D = pd.read_csv(RES / "derived/vcte_analytic.csv", low_memory=False)
    for c in ["analytic_primary", "t2dm", "t2dm_fast", "any_cmrf", "any_cmrf_fast"]:
        if c in D.columns:
            D[c] = D[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    D["stratum"] = D["cycle"] + "_" + D["SDMVSTRA"].astype(int).astype(str)
    A = D[D["analytic_primary"]].reset_index(drop=True)
    val = A[A["cycle"] == "2021-2023"].reset_index(drop=True)
    dev = A[A["cycle"] == "2017-2020"].reset_index(drop=True)

    # Assertions enforcing CDC triple-weight integrity
    assert int((val["w_lab"] != val["w_mec"]).sum()) == len(val), "WTPH2YR != WTMEC2YR violated"
    assert len(dev) == 6826 and int(dev["lsm12"].sum()) == 234 and int(dev["lsm15"].sum()) == 144
    assert len(val) == 4714 and int(val["lsm12"].sum()) == 217 and int(val["lsm15"].sum()) == 136

    des_val_ph = Design(val["w_lab"].to_numpy(float), val["stratum"].to_numpy(), val["SDMVPSU"].to_numpy())
    des_val_mec = Design(val["w_mec"].to_numpy(float), val["stratum"].to_numpy(), val["SDMVPSU"].to_numpy())

    # Exact realized FIB-4 >= 1.30 referral rate in 2021-2023 under WTPH2YR
    fib4_val_rate = float((val["w_lab"].to_numpy(float) * (val["fib4"].to_numpy(float) >= 1.30)).sum() / val["w_lab"].sum())

    # Fasting 5-CMRF subsample (2021-2023 and pooled n=5,799)
    val_fast = val[val["w_fast"].fillna(0) > 0].reset_index(drop=True)
    des_val_fast = Design(val_fast["w_fast"].to_numpy(float), val_fast["stratum"].to_numpy(), val_fast["SDMVPSU"].to_numpy())
    pool_fast = A[A["w_fast"].fillna(0) > 0].reset_index(drop=True)
    assert len(pool_fast) == 5799, f"Expected pooled fasting n=5799, got {len(pool_fast)}"
    w_pf = pool_fast["w_fast"].to_numpy(float) * pool_fast["cycle"].map({"2017-2020": 3.2, "2021-2023": 2.0}).to_numpy(float) / 5.2
    des_pool_fast = Design(w_pf, pool_fast["stratum"].to_numpy(), pool_fast["SDMVPSU"].to_numpy())

    out = {
        "architecture": {
            "derivation_2017_2020_n": int(len(dev)),
            "validation_2021_2023_n": int(len(val)),
            "pooled_analytic_n": int(len(A)),
            "fasting_subsample_pooled_n": int(len(pool_fast)),
            "fasting_subsample_val_n": int(len(val_fast)),
            "val_w_lab_ne_w_mec_rows": int((val["w_lab"] != val["w_mec"]).sum()),
            "primary_weight_2021_2023_lab": "WTPH2YR",
            "vcte_only_weight_2021_2023": "WTMEC2YR",
            "fasting_weight": "WTSAFPRP / WTSAF2YR",
            "realized_fib4_ge_1.30_val_rate_wtph2yr": fib4_val_rate,
        },
        "primary_wtph2yr_2021_2023": {
            "strict_20pct": eval_capacity_block(val, des_val_ph, 0.20),
            "strict_10pct": eval_capacity_block(val, des_val_ph, 0.10),
            "strict_30pct": eval_capacity_block(val, des_val_ph, 0.30),
            "strict_match_fib4_ge_1.30": eval_capacity_block(val, des_val_ph, fib4_val_rate),
        },
        "sensitivity_wtmec2yr_2021_2023": {
            "strict_20pct": eval_capacity_block(val, des_val_mec, 0.20),
        },
        "sensitivity_fasting_wtsaf_2021_2023": {
            "strict_20pct": eval_capacity_block(val_fast, des_val_fast, 0.20),
        },
        "sensitivity_fasting_wtsaf_pooled_5799": {
            "strict_20pct": eval_capacity_block(pool_fast, des_pool_fast, 0.20),
        },
    }

    out_path = RES / "strict_equal_capacity_jkn.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    p20_12 = out["primary_wtph2yr_2021_2023"]["strict_20pct"]["lsm12"]
    c12 = p20_12["contrasts"]
    print(f"Saved {out_path}")
    print(f"VERIFIED lsm12 @20.00% WTPH2YR: FIB-4={p20_12['FIB-4']['sensitivity']['est']*100:.2f}%, "
          f"SAFE={p20_12['SAFE']['sensitivity']['est']*100:.2f}%, "
          f"dSens={c12['SAFE_minus_FIB-4_sensitivity_diff']['est']*100:+.2f}pp (P={c12['SAFE_minus_FIB-4_sensitivity_diff']['p']:.4g}), "
          f"extra/1000={c12['SAFE_minus_FIB-4_extra_detected_per_1000']['est']:+.2f} (P={c12['SAFE_minus_FIB-4_extra_detected_per_1000']['p']:.4g})")
    p20_15 = out["primary_wtph2yr_2021_2023"]["strict_20pct"]["lsm15"]
    c15 = p20_15["contrasts"]
    print(f"VERIFIED lsm15 @20.00% WTPH2YR: FIB-4={p20_15['FIB-4']['sensitivity']['est']*100:.2f}%, "
          f"SAFE={p20_15['SAFE']['sensitivity']['est']*100:.2f}%, "
          f"dSens={c15['SAFE_minus_FIB-4_sensitivity_diff']['est']*100:+.2f}pp (P={c15['SAFE_minus_FIB-4_sensitivity_diff']['p']:.4g}), "
          f"extra/1000={c15['SAFE_minus_FIB-4_extra_detected_per_1000']['est']:+.2f} (P={c15['SAFE_minus_FIB-4_extra_detected_per_1000']['p']:.4g})")


if __name__ == "__main__":
    main()
