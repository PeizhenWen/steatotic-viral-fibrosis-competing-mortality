#!/usr/bin/env python3
"""Stage 2a — Modules 1 and 2: survey-weighted diagnostic stress test of FIB-4, SAFE, APRI and NFS against VCTE,
temporal (pre- vs post-pandemic) calibration drift, decision curves, NRI, equity audit and prevalence drift.

All estimates use NHANES strata/PSU with JKn replicate variance. Primary weights: WTMECPRP (2017-March 2020) and
WTPH2YR (2021-2023 phlebotomy weight released for laboratory analytes; WTMEC2YR used for VCTE-only prevalence and
as sensitivity). Fasting-subsample sensitivity track: WTSAFPRP / WTSAF2YR.
Output: results/module12_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from survey_utils import Design, p_from_reps, wauc, wlogit, wprop

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
D = pd.read_csv(RES / "derived/vcte_analytic.csv", low_memory=False)
for c in ["reliable", "probe_xl", "t2dm", "t2dm_fast", "viral", "sld", "analytic", "analytic_primary", "asian",
          "lean_asian", "cmrf_adip", "cmrf_gluc", "cmrf_bp", "cmrf_hdl", "cmrf_tg", "any_cmrf", "hbsag", "hcv_rna"]:
    D[c] = D[c].astype(str).str.lower().isin(["true", "1", "1.0"])
D["stratum"] = D["cycle"] + "_" + D["SDMVSTRA"].astype(int).astype(str)
YEARS = {"2017-2020": 3.2, "2021-2023": 2.0}
CYCLES = ["2017-2020", "2021-2023"]
TARGETS = [8, 12, 15, 20]
PT_GRID = [round(x, 3) for x in np.arange(0.01, 0.301, 0.01)]


def strip(d):
    return {k: v for k, v in d.items() if k != "reps"}


def design_for(df, wcol, pooled=False):
    w = df[wcol].to_numpy(float)
    if pooled:
        w = w * df["cycle"].map(YEARS).to_numpy(float) / 5.2
    return Design(w, df["stratum"].to_numpy(), df["SDMVPSU"].to_numpy())


def strategies(df):
    f, s, a, n, age, dm = df["fib4"], df["safe"], df["apri"], df["nfs"], df["age"], df["t2dm"]
    fib_age = np.where(age >= 65, f >= 2.0, f >= 1.30)
    return {
        "FIB-4 >=1.30": (f >= 1.30).to_numpy(),
        "FIB-4 age-adjusted": fib_age,
        "FIB-4 >2.67": (f > 2.67).to_numpy(),
        "SAFE >=0": (s >= 0).to_numpy(),
        "SAFE >=100": (s >= 100).to_numpy(),
        "APRI >=0.5": (a >= 0.5).to_numpy(),
        "APRI >=1.0": (a >= 1.0).to_numpy(),
        "NFS >=-1.455": (n >= -1.455).to_numpy(),
        "NFS >0.676": (n > 0.676).to_numpy(),
        "Diabetes-modified two-tier": (fib_age | dm.to_numpy()),
        "FIB-4 plus SAFE rescue": (fib_age | (s >= 100).to_numpy()),
    }


def binary_metrics(des, test, dis, dom):
    test, dis, dom = np.asarray(test, bool), np.asarray(dis, bool), np.asarray(dom, bool)
    out = {
        "sensitivity": wprop(des, test, dom & dis),
        "specificity": wprop(des, ~test, dom & ~dis),
        "ppv": wprop(des, dis, dom & test),
        "npv": wprop(des, ~dis, dom & ~test),
        "referral_rate": wprop(des, test, dom),
        "prevalence": wprop(des, dis, dom),
        "tp_rate": wprop(des, test & dis, dom),
        "fp_rate": wprop(des, test & ~dis, dom),
        "fn_rate": wprop(des, ~test & dis, dom),
    }
    sens, spec = out["sensitivity"], out["specificity"]
    fnr = dict(sens)
    fnr.update(est=1 - sens["est"], lo=1 - sens["hi"], hi=1 - sens["lo"], reps=1 - sens["reps"],
               events=int(sens["n"] - sens["events"]))
    out["fnr"] = fnr
    fpr = dict(spec)
    fpr.update(est=1 - spec["est"], lo=1 - spec["hi"], hi=1 - spec["lo"], reps=1 - spec["reps"],
               events=int(spec["n"] - spec["events"]))
    out["fpr"] = fpr
    return out


def net_benefit(des, test, dis, dom, pt):
    tp = wprop(des, np.asarray(test) & np.asarray(dis), dom)
    fp = wprop(des, np.asarray(test) & ~np.asarray(dis), dom)
    odds = pt / (1 - pt)
    est = tp["est"] - fp["est"] * odds
    reps = tp["reps"] - fp["reps"] * odds
    return est, reps


def ci_from(des, est, reps, null=0.0):
    _, se, lo, hi = des.ci(est, reps)
    p = None if null is None else p_from_reps(des, est, reps, null=null)
    return {"est": float(est), "se": float(se), "lo": float(lo), "hi": float(hi), "p": p}


def score_transform(name, df):
    if name == "FIB-4":
        return np.log(df["fib4"].to_numpy())
    if name == "SAFE":
        return df["safe"].to_numpy() / 100.0
    if name == "APRI":
        return np.log(df["apri"].to_numpy())
    return df["nfs"].to_numpy()


def match_referral_threshold(score, w, target_rate):
    """Cutoff t (refer if score >= t) whose weighted referral rate is closest to target_rate."""
    s = np.asarray(score, float)
    w = np.asarray(w, float)
    ok = np.isfinite(s) & np.isfinite(w) & (w > 0)
    s, w = s[ok], w[ok]
    order = np.argsort(-s)
    s, w = s[order], w[order]
    total = float(w.sum())
    csum = 0.0
    best = (float(s[0]), 1.0, 0.0)
    i = 0
    n = len(s)
    while i < n:
        v = s[i]
        while i < n and s[i] == v:
            csum += float(w[i])
            i += 1
        achieved = csum / total
        diff = abs(achieved - target_rate)
        if diff < best[1] - 1e-15 or (abs(diff - best[1]) <= 1e-15 and achieved <= target_rate):
            best = (float(v), diff, float(achieved))
        if achieved >= target_rate + 0.08 and best[1] < 0.03:
            break
    return best[0], best[2]


def wquantile(x, w, q):
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & (w > 0)
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(x[o][np.searchsorted(cw, qq)]) for qq in q]


def main():
    R = {"design": {}, "flow": json.loads((RES / "derived/vcte_flow.json").read_text())}
    A = D[D["analytic_primary"]].reset_index(drop=True)
    des_c = {c: design_for(A[A.cycle == c].reset_index(drop=True), "w_lab") for c in CYCLES}
    sub = {c: A[A.cycle == c].reset_index(drop=True) for c in CYCLES}
    des_pool = design_for(A, "w_lab", pooled=True)
    for c in CYCLES:
        R["design"][c] = {"n": int(len(sub[c])), "df": int(des_c[c].df), "replicates": int(des_c[c].rep.shape[1]),
                          "weighted_population": float(des_c[c].w.sum())}
    R["design"]["pooled"] = {"n": int(len(A)), "df": int(des_pool.df), "replicates": int(des_pool.rep.shape[1])}
    R["unweighted_counts"] = {c: {f"lsm{t}": int(sub[c][f"lsm{t}"].sum()) for t in TARGETS} for c in CYCLES}

    # ---------------- Table 1 baseline (weighted) ----------------
    t1 = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        allt = np.ones(len(df), bool)
        row = {"n": int(len(df))}
        for lab, arr in [("male", df.male == 1), ("age_ge65", df.age >= 65), ("hispanic", df.race4 == "Hispanic"),
                         ("nh_white", df.race4 == "Non-Hispanic White"), ("nh_black", df.race4 == "Non-Hispanic Black"),
                         ("nh_asian", df.race4 == "Non-Hispanic Asian"), ("other_race", df.race4 == "Other/Multiracial"),
                         ("obesity", df.BMXBMI >= 30), ("t2dm", df.t2dm), ("cmrf_any", df.any_cmrf),
                         ("htn_cmrf", df.cmrf_bp), ("alc_moderate", df.alc_cat == "moderate"), ("alc_heavy", df.alc_cat == "heavy"),
                         ("hbsag", df.hbsag), ("hcv_rna", df.hcv_rna), ("sld_cap274", df.sld), ("probe_xl", df.probe_xl),
                         ("lsm8", df.lsm8 == 1), ("lsm12", df.lsm12 == 1), ("lsm15", df.lsm15 == 1), ("lsm20", df.lsm20 == 1),
                         ("fib4_lt130", df.fib4 < 1.30), ("fib4_130_267", (df.fib4 >= 1.30) & (df.fib4 <= 2.67)), ("fib4_gt267", df.fib4 > 2.67),
                         ("safe_lt0", df.safe < 0), ("safe_0_100", (df.safe >= 0) & (df.safe < 100)), ("safe_ge100", df.safe >= 100)]:
            row[lab] = strip(wprop(des, arr.to_numpy().astype(float), allt))
        for et in ["MASLD", "MetALD", "ALD", "Viral hepatitis", "Cryptogenic SLD", "No SLD"]:
            row[f"etiology_{et}"] = strip(wprop(des, (df.etiology == et).to_numpy().astype(float), allt))
        for v in ["age", "BMXBMI", "lsm", "cap", "fib4", "safe", "apri", "nfs", "LBXSASSI", "LBXSATSI", "LBXPLTSI", "LBXGH"]:
            q = wquantile(df[v], des.w, [0.25, 0.5, 0.75])
            x = df[v].to_numpy(float)
            ok = np.isfinite(x)
            row[f"{v}_median_iqr"] = q
            row[f"{v}_mean"] = float(np.sum(des.w[ok] * x[ok]) / des.w[ok].sum())
        t1[c] = row
    R["table1"] = t1

    # ---------------- Module 1: diagnostic accuracy by cycle ----------------
    diag = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        S = strategies(df)
        allt = np.ones(len(df), bool)
        diag[c] = {}
        for t in TARGETS:
            dis = (df[f"lsm{t}"] == 1).to_numpy()
            diag[c][f"lsm{t}"] = {}
            for sname, test in S.items():
                m = binary_metrics(des, test, dis, allt)
                diag[c][f"lsm{t}"][sname] = {k: strip(v) for k, v in m.items()}
                diag[c][f"lsm{t}"][sname]["n_pos_unweighted"] = int(dis.sum())
                diag[c][f"lsm{t}"][sname]["n_missed_unweighted"] = int((dis & ~test).sum())
            # FIB-4 indeterminate zone share
            fz = ((df.fib4 >= 1.30) & (df.fib4 <= 2.67)).to_numpy()
            diag[c][f"lsm{t}"]["FIB-4 indeterminate share"] = strip(wprop(des, fz.astype(float), allt))
            diag[c][f"lsm{t}"]["FIB-4 indeterminate share among positives"] = strip(wprop(des, fz.astype(float), dis))
    R["diagnostic"] = diag

    # elderly over-referral (LSM <8 kPa) as in step-0, by cycle
    eld = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        S = strategies(df)
        nofib = (df.lsm < 8).to_numpy()
        for grp, g in [("age_ge65", (df.age >= 65).to_numpy()), ("age_lt65", (df.age < 65).to_numpy())]:
            for sname in ["FIB-4 >=1.30", "FIB-4 age-adjusted", "SAFE >=0", "SAFE >=100", "APRI >=0.5", "NFS >=-1.455", "Diabetes-modified two-tier", "FIB-4 plus SAFE rescue"]:
                eld.setdefault(c, {}).setdefault(grp, {})[sname] = strip(wprop(des, S[sname].astype(float), nofib & g))
    R["over_referral_lsm_lt8"] = eld

    # ---------------- AUROC + paired differences ----------------
    auc = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        auc[c] = {}
        for t in TARGETS:
            y = (df[f"lsm{t}"] == 1).to_numpy()
            res = {}
            for nm, col in [("FIB-4", "fib4"), ("SAFE", "safe"), ("APRI", "apri"), ("NFS", "nfs")]:
                res[nm] = wauc(des, df[col].to_numpy(), y)
            out = {k: strip(v) for k, v in res.items()}
            for other in ["FIB-4", "APRI", "NFS"]:
                diff = res["SAFE"]["est"] - res[other]["est"]
                out[f"SAFE minus {other}"] = ci_from(des, diff, res["SAFE"]["reps"] - res[other]["reps"])
            auc[c][f"lsm{t}"] = out
    R["auroc"] = auc

    # AUROC drift (post minus pre), independent samples
    drift_auc = {}
    for t in TARGETS:
        for nm in ["FIB-4", "SAFE", "APRI", "NFS"]:
            a1, a2 = auc["2017-2020"][f"lsm{t}"][nm], auc["2021-2023"][f"lsm{t}"][nm]
            diff = a2["est"] - a1["est"]
            se = float(np.sqrt(a1["se"] ** 2 + a2["se"] ** 2))
            from scipy import stats
            drift_auc.setdefault(f"lsm{t}", {})[nm] = {"diff": diff, "se": se, "lo": diff - 1.96 * se, "hi": diff + 1.96 * se,
                                                       "p": float(2 * stats.norm.sf(abs(diff / se)))}
    R["auroc_drift"] = drift_auc

    # ---------------- Temporal calibration (derive 2017-2020, validate 2021-2023) ----------------
    # Variance adds an independent derivation jackknife (coefficients refit) to the validation jackknife.
    from scipy import stats as scipy_stats

    def satterthwaite_ci(est, var_d, var_v, df_d, df_v, null):
        var = float(var_d) + float(var_v)
        se = float(np.sqrt(var)) if var > 0 else float("nan")
        if var_d > 0 and var_v > 0 and df_d > 0 and df_v > 0:
            df = (var ** 2) / ((var_d ** 2) / df_d + (var_v ** 2) / df_v)
        elif var_v > 0:
            df = float(df_v)
        else:
            df = float(df_d)
        df = float(max(df, 1.0))
        if not np.isfinite(se) or se == 0 or not np.isfinite(est):
            lo = hi = float("nan")
            p = None
        else:
            tcrit = float(scipy_stats.t.ppf(0.975, df))
            lo, hi = float(est - tcrit * se), float(est + tcrit * se)
            p = None if null is None else float(2 * scipy_stats.t.sf(abs((est - null) / se), df))
        return {"est": float(est), "se": se, "lo": lo, "hi": hi, "p": p, "df": df,
                "var_derivation": float(var_d), "var_validation": float(var_v)}

    cal = {}
    dev, val = sub["2017-2020"], sub["2021-2023"]
    dv, vv = des_c["2017-2020"], des_c["2021-2023"]
    for t in [12, 15]:
        ydev = dev[f"lsm{t}"].to_numpy(float)
        yval = val[f"lsm{t}"].to_numpy(float)
        cal[f"lsm{t}"] = {}
        for nm in ["FIB-4", "SAFE", "APRI", "NFS"]:
            xd = np.column_stack([np.ones(len(dev)), score_transform(nm, dev)])
            xv = np.column_stack([np.ones(len(val)), score_transform(nm, val)])

            def eval_cal(beta, w, xv=xv, yval=yval):
                lp = xv @ beta
                pr = 1 / (1 + np.exp(-np.clip(lp, -30, 30)))
                a = 0.0
                for _ in range(50):
                    p = 1 / (1 + np.exp(-np.clip(lp + a, -30, 30)))
                    g = float(np.sum(w * (yval - p)))
                    h = float(np.sum(w * p * (1 - p)))
                    if h <= 1e-12:
                        break
                    step = g / h
                    a += step
                    if abs(step) < 1e-10:
                        break
                b = wlogit(np.column_stack([np.ones(len(lp)), lp]), yval, w)
                den = float(np.sum(w * pr))
                oe = float(np.sum(w * yval) / den) if den > 0 else float("nan")
                brier = float(np.sum(w * (yval - pr) ** 2) / max(float(np.sum(w)), 1e-12))
                return np.array([a, float(b[1]), oe, brier])

            beta = wlogit(xd, ydev, dv.w)
            full = eval_cal(beta, vv.w)
            reps_v = np.vstack([eval_cal(beta, vv.rep[:, r]) for r in range(vv.rep.shape[1])])
            reps_d = []
            for r in range(dv.rep.shape[1]):
                try:
                    beta_r = wlogit(xd, ydev, dv.rep[:, r])
                    reps_d.append(eval_cal(beta_r, vv.w))
                except Exception:
                    reps_d.append(np.full(4, np.nan))
            reps_d = np.vstack(reps_d)
            pr = 1 / (1 + np.exp(-np.clip(xv @ beta, -30, 30)))
            entry = {"derivation_coef": [float(beta[0]), float(beta[1])],
                     "variance_method": "independent two-sample jackknife; derivation coefficients refit"}
            for i, (k, null) in enumerate([
                ("citl_intercept", 0.0), ("calibration_slope", 1.0),
                ("observed_expected_ratio", 1.0), ("brier", None),
            ]):
                entry[k] = satterthwaite_ci(full[i], dv.var(full[i], reps_d[:, i]), vv.var(full[i], reps_v[:, i]),
                                            dv.df, vv.df, null)
            # decile calibration plot data
            order = np.argsort(pr)
            bins = np.array_split(order, 10)
            entry["deciles"] = [{"pred": float(np.sum(vv.w[b] * pr[b]) / vv.w[b].sum()),
                                 "obs": float(np.sum(vv.w[b] * yval[b]) / vv.w[b].sum()), "n": int(len(b))} for b in bins]
            # derivation (apparent) deciles for comparison
            prd = 1 / (1 + np.exp(-(xd @ beta)))
            od = np.argsort(prd)
            entry["deciles_derivation"] = [{"pred": float(np.sum(dv.w[b] * prd[b]) / dv.w[b].sum()),
                                            "obs": float(np.sum(dv.w[b] * ydev[b]) / dv.w[b].sum()), "n": int(len(b))}
                                           for b in np.array_split(od, 10)]
            cal[f"lsm{t}"][nm] = entry
            cal[f"lsm{t}"][nm]["_pred_val"] = pr  # internal only
    # ---------------- Decision curve analysis ----------------
    dca = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        S = strategies(df)
        allt = np.ones(len(df), bool)
        dca[c] = {}
        for t in [12, 15]:
            dis = (df[f"lsm{t}"] == 1).to_numpy()
            curves = {}
            for sname in ["FIB-4 >=1.30", "FIB-4 age-adjusted", "SAFE >=0", "SAFE >=100", "APRI >=0.5", "NFS >=-1.455",
                          "Diabetes-modified two-tier", "FIB-4 plus SAFE rescue"]:
                curves[sname] = [net_benefit(des, S[sname], dis, allt, pt)[0] for pt in PT_GRID]
            prev = wprop(des, dis.astype(float), allt)["est"]
            curves["Refer all"] = [prev - (1 - prev) * pt / (1 - pt) for pt in PT_GRID]
            curves["Refer none"] = [0.0 for _ in PT_GRID]
            key = {}
            for pt in (0.02, 0.05, 0.10):
                nb = {s: net_benefit(des, S[s], dis, allt, pt) for s in ["FIB-4 >=1.30", "FIB-4 age-adjusted", "SAFE >=0", "Diabetes-modified two-tier", "FIB-4 plus SAFE rescue"]}
                ent = {s: ci_from(des, v[0], v[1]) for s, v in nb.items()}
                ent["SAFE >=0 minus FIB-4 >=1.30"] = ci_from(des, nb["SAFE >=0"][0] - nb["FIB-4 >=1.30"][0], nb["SAFE >=0"][1] - nb["FIB-4 >=1.30"][1])
                ent["Diabetes-modified minus FIB-4 age-adjusted"] = ci_from(des, nb["Diabetes-modified two-tier"][0] - nb["FIB-4 age-adjusted"][0], nb["Diabetes-modified two-tier"][1] - nb["FIB-4 age-adjusted"][1])
                ent["FIB-4 plus SAFE rescue minus FIB-4 age-adjusted"] = ci_from(des, nb["FIB-4 plus SAFE rescue"][0] - nb["FIB-4 age-adjusted"][0], nb["FIB-4 plus SAFE rescue"][1] - nb["FIB-4 age-adjusted"][1])
                key[f"pt_{pt}"] = ent
            dca[c][f"lsm{t}"] = {"pt_grid": PT_GRID, "curves": curves, "key_thresholds": key}
    # model-based DCA in temporal validation cohort (2021-2023) using models derived in 2017-2020
    for t in [12, 15]:
        dis = (val[f"lsm{t}"] == 1).to_numpy()
        allt = np.ones(len(val), bool)
        mcurves = {}
        for nm in ["FIB-4", "SAFE", "APRI", "NFS"]:
            pr = cal[f"lsm{t}"][nm]["_pred_val"]
            mcurves[f"{nm} model"] = [net_benefit(vv, pr >= pt, dis, allt, pt)[0] for pt in PT_GRID]
        dca["2021-2023"][f"lsm{t}"]["model_curves_temporal_validation"] = mcurves
    for t in [12, 15]:
        for nm in ["FIB-4", "SAFE", "APRI", "NFS"]:
            cal[f"lsm{t}"][nm].pop("_pred_val")
    R["calibration_temporal"] = cal
    R["dca"] = dca

    # ---------------- NRI: SAFE >=0 vs FIB-4 >=1.30 and vs age-adjusted FIB-4 ----------------
    nri = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        S = strategies(df)
        nri[c] = {}
        for t in [12, 15]:
            dis = (df[f"lsm{t}"] == 1).to_numpy()
            for ref in ["FIB-4 >=1.30", "FIB-4 age-adjusted"]:
                new, old = S["SAFE >=0"], S[ref]
                up, down = new & ~old, ~new & old
                ue, de_ = wprop(des, up.astype(float), dis), wprop(des, down.astype(float), dis)
                un, dn = wprop(des, up.astype(float), ~dis), wprop(des, down.astype(float), ~dis)
                ev = ue["est"] - de_["est"]
                ne = dn["est"] - un["est"]
                nri[c][f"lsm{t}_SAFE_vs_{ref}"] = {
                    "event_nri": ci_from(des, ev, ue["reps"] - de_["reps"]),
                    "nonevent_nri": ci_from(des, ne, dn["reps"] - un["reps"]),
                    "total_nri": ci_from(des, ev + ne, ue["reps"] - de_["reps"] + dn["reps"] - un["reps"]),
                    "events_reclassified_up": strip(ue), "events_reclassified_down": strip(de_),
                }
            # proportion of FIB-4 (<1.30) false negatives rescued by SAFE >=0 / >=100
            fn = dis & ~S["FIB-4 >=1.30"]
            nri[c][f"lsm{t}_fib4_false_negatives_rescued_by_SAFE_ge0"] = strip(wprop(des, S["SAFE >=0"].astype(float), fn))
            nri[c][f"lsm{t}_fib4_false_negatives_rescued_by_SAFE_ge100"] = strip(wprop(des, S["SAFE >=100"].astype(float), fn))
            nri[c][f"lsm{t}_fib4_false_negatives_t2dm"] = strip(wprop(des, df.t2dm.to_numpy().astype(float), fn))
            nri[c][f"lsm{t}_fib4_false_negatives_n"] = int(fn.sum())
    R["nri"] = nri

    # ---------------- Equity audit (pooled cycles) ----------------
    strata_defs = {
        "Etiology": [(e, A.etiology == e) for e in ["MASLD", "MetALD", "ALD", "Viral hepatitis", "No SLD"]],
        "Age": [("<35", A.age < 35), ("35-64", (A.age >= 35) & (A.age < 65)), (">=65", A.age >= 65)],
        "Type 2 diabetes": [("Yes", A.t2dm), ("No", ~A.t2dm)],
        "Race/ethnicity": [(r, A.race4 == r) for r in ["Non-Hispanic White", "Non-Hispanic Black", "Hispanic", "Non-Hispanic Asian"]],
        "Sex": [("Male", A.male == 1), ("Female", A.male == 0)],
        "BMI": [(b, A.bmi_cat == b) for b in ["<25", "25-29.9", "30-34.9", ">=35"]],
        "Probe": [("M", ~A.probe_xl), ("XL", A.probe_xl)],
        "Cycle": [(c, A.cycle == c) for c in CYCLES],
    }
    S = strategies(A)
    eq = {}
    for t in [12, 15]:
        dis = (A[f"lsm{t}"] == 1).to_numpy()
        nofib = (A.lsm < 8).to_numpy()
        eq[f"lsm{t}"] = {}
        for sname in ["FIB-4 >=1.30", "FIB-4 age-adjusted", "SAFE >=0", "APRI >=0.5", "NFS >=-1.455", "Diabetes-modified two-tier", "FIB-4 plus SAFE rescue"]:
            test = S[sname]
            ent = {}
            for dim, levels in strata_defs.items():
                ent[dim] = {}
                sens_list = []
                for lev, mask in levels:
                    mk = mask.to_numpy() if hasattr(mask, "to_numpy") else np.asarray(mask)
                    se = wprop(des_pool, test.astype(float), mk & dis)
                    fnr = {"est": 1 - se["est"], "lo": 1 - se["hi"], "hi": 1 - se["lo"], "se": se["se"], "n": se["n"], "events": se["n"] - se["events"]}
                    over = strip(wprop(des_pool, test.astype(float), mk & nofib))
                    ref = strip(wprop(des_pool, test.astype(float), mk))
                    prev = strip(wprop(des_pool, dis.astype(float), mk))
                    ent[dim][lev] = {"fnr": fnr, "over_referral_lsm_lt8": over, "referral_rate": ref, "prevalence": prev,
                                     "n_total": int(mk.sum()), "n_pos": int((mk & dis).sum()), "reliable": bool((mk & dis).sum() >= 30)}
                    if (mk & dis).sum() >= 30:
                        sens_list.append(se["est"])
                ent[dim]["equal_opportunity_difference"] = float(max(sens_list) - min(sens_list)) if len(sens_list) >= 2 else None
            eq[f"lsm{t}"][sname] = ent
    R["equity"] = eq

    # ---------------- Module 2: prevalence drift ----------------
    from scipy import stats
    drift = {}
    # VCTE-only prevalence among all adults >=20 with complete VCTE (WTMECPRP / WTMEC2YR)
    V = D[(D.age >= 20)].reset_index(drop=True)
    vs = {c: V[V.cycle == c].reset_index(drop=True) for c in CYCLES}
    vd = {c: design_for(vs[c], "w_mec") for c in CYCLES}
    measures = {"LSM >=8 kPa": lambda d: d.lsm >= 8, "LSM >=12 kPa": lambda d: d.lsm >= 12, "LSM >=15 kPa": lambda d: d.lsm >= 15,
                "LSM >=20 kPa": lambda d: d.lsm >= 20, "CAP >=248 dB/m": lambda d: d.cap >= 248, "CAP >=274 dB/m": lambda d: d.cap >= 274,
                "CAP >=285 dB/m": lambda d: d.cap >= 285}
    for nm, fn in measures.items():
        e = {c: wprop(vd[c], fn(vs[c]).to_numpy().astype(float)) for c in CYCLES}
        diff = e["2021-2023"]["est"] - e["2017-2020"]["est"]
        v1, v2 = e["2017-2020"]["se"] ** 2, e["2021-2023"]["se"] ** 2
        var = v1 + v2
        se = float(np.sqrt(var))
        df_satt = float((var ** 2) / ((v1 ** 2) / vd["2017-2020"].df + (v2 ** 2) / vd["2021-2023"].df))
        tcrit = float(stats.t.ppf(0.975, df_satt))
        drift[nm] = {c: strip(e[c]) for c in CYCLES}
        drift[nm]["difference"] = {
            "est": diff, "se": se, "df": df_satt,
            "lo": diff - tcrit * se, "hi": diff + tcrit * se,
            "p": float(2 * stats.t.sf(abs(diff / se), df_satt)),
            "p_normal_approx": float(2 * stats.norm.sf(abs(diff / se))),
        }
        drift[nm]["relative_change"] = diff / e["2017-2020"]["est"]
    R["drift_vcte_only"] = {"n": {c: int(len(vs[c])) for c in CYCLES}, "estimates": drift}
    # etiology and lab-based drift (analytic sample, lab weights)
    edr = {}
    for nm, fn in {**{f"Etiology {e}": (lambda d, e=e: d.etiology == e) for e in ["MASLD", "MetALD", "ALD", "Viral hepatitis", "Cryptogenic SLD", "SLD, alcohol unrecorded", "No SLD"]},
                   "MetALD or ALD": lambda d: d.etiology.isin(["MetALD", "ALD"]), "Type 2 diabetes": lambda d: d.t2dm,
                   "Obesity BMI >=30": lambda d: d.BMXBMI >= 30, "Moderate or heavy alcohol": lambda d: d.alc_cat.isin(["moderate", "heavy"])}.items():
        e = {c: wprop(des_c[c], fn(sub[c]).to_numpy().astype(float)) for c in CYCLES}
        diff = e["2021-2023"]["est"] - e["2017-2020"]["est"]
        se = float(np.sqrt(e["2021-2023"]["se"] ** 2 + e["2017-2020"]["se"] ** 2))
        edr[nm] = {c: strip(e[c]) for c in CYCLES}
        edr[nm]["difference"] = {"est": diff, "se": se, "lo": diff - 1.96 * se, "hi": diff + 1.96 * se, "p": float(2 * stats.norm.sf(abs(diff / se)))}
    R["drift_lab_sample"] = edr
    # FNR stability
    fstab = {}
    for t in [12, 15]:
        for sname in ["FIB-4 >=1.30", "FIB-4 age-adjusted", "SAFE >=0", "Diabetes-modified two-tier"]:
            a1 = diag["2017-2020"][f"lsm{t}"][sname]["fnr"]
            a2 = diag["2021-2023"][f"lsm{t}"][sname]["fnr"]
            diff = a2["est"] - a1["est"]
            se = float(np.sqrt(a1["se"] ** 2 + a2["se"] ** 2))
            fstab.setdefault(f"lsm{t}", {})[sname] = {"diff": diff, "se": se, "lo": diff - 1.96 * se, "hi": diff + 1.96 * se,
                                                       "p": float(2 * stats.norm.sf(abs(diff / se)))}
    R["fnr_drift"] = fstab
    # Standardized (g-computation) cycle contrast for LSM >=12/15 among analytic sample
    std = {}
    A["age5"] = pd.cut(A.age, [0, 34.99, 49.99, 64.99, 74.99, 200], labels=False)
    X_base = pd.get_dummies(A[["age5", "race4", "bmi_cat"]].astype(str), drop_first=True).astype(float)
    X_base["male"] = A.male.astype(float)
    X_base["t2dm"] = A.t2dm.astype(float)
    X_base["alc_modheavy"] = A.alc_cat.isin(["moderate", "heavy"]).astype(float)
    post = (A.cycle == "2021-2023").astype(float).to_numpy()
    Xc = np.column_stack([np.ones(len(A)), post, X_base.to_numpy()])
    for t in [8, 12, 15, 20]:
        y = A[f"lsm{t}"].to_numpy(float)

        def gcomp(w):
            b = wlogit(Xc, y, w)
            X1, X0 = Xc.copy(), Xc.copy()
            X1[:, 1], X0[:, 1] = 1, 0
            p1 = np.sum(w / (1 + np.exp(-(X1 @ b)))) / w.sum()
            p0 = np.sum(w / (1 + np.exp(-(X0 @ b)))) / w.sum()
            crude1 = np.sum(w * y * post) / np.sum(w * post)
            crude0 = np.sum(w * y * (1 - post)) / np.sum(w * (1 - post))
            return np.array([p0, p1, p1 - p0, p1 / p0, crude1 - crude0, b[1]])

        full = gcomp(des_pool.w)
        reps = np.array([gcomp(des_pool.rep[:, r]) for r in range(des_pool.rep.shape[1])])
        ent = {}
        null_for = {"std_prev_pre": None, "std_prev_post": None, "std_difference": 0.0,
                    "std_ratio": 1.0, "crude_difference_pooled_weights": 0.0}
        for i, k in enumerate(["std_prev_pre", "std_prev_post", "std_difference", "std_ratio", "crude_difference_pooled_weights"]):
            ent[k] = ci_from(des_pool, full[i], reps[:, i], null=null_for[k])
        # Exact log-scale CI for adjusted OR
        log_or = ci_from(des_pool, full[5], reps[:, 5])
        ent["adjusted_or_post_vs_pre"] = {
            "est": float(np.exp(log_or["est"])),
            "lo": float(np.exp(log_or["lo"])),
            "hi": float(np.exp(log_or["hi"])),
            "se_log": log_or["se"],
            "p": log_or["p"],
        }
        ent["share_of_crude_difference_explained_by_composition"] = float(1 - full[2] / full[4]) if full[4] != 0 else None
        std[f"lsm{t}"] = ent
    R["drift_standardized"] = std

    # Cycle-stratified LSM prevalence by etiology (for Figure 1B & Table S3)
    by_et_cyc = {}
    for et in ["MASLD", "MetALD", "ALD", "Viral hepatitis", "No SLD"]:
        by_et_cyc[et] = {}
        for c in CYCLES + ["pooled"]:
            df = A if c == "pooled" else sub[c]
            des = des_pool if c == "pooled" else des_c[c]
            mk = (df.etiology == et).to_numpy()
            by_et_cyc[et][c] = {f"lsm{t}": strip(wprop(des, (df[f"lsm{t}"] == 1).to_numpy().astype(float), mk)) for t in TARGETS}
            by_et_cyc[et][c]["n"] = int(mk.sum())
    R["prevalence_by_etiology_cycle"] = by_et_cyc

    # Lean & Asian-American MASLD audit (BMI <25 overall, Asian BMI 23-24.9, Asian BMI <25)
    lean_audit = {}
    for lab, mk in [
        ("Asian_BMI_23_24.9", A.lean_asian.to_numpy()),
        ("Asian_BMI_lt25", (A.asian & (A.BMXBMI < 25)).to_numpy()),
        ("NonAsian_BMI_lt25", (~A.asian & (A.BMXBMI < 25)).to_numpy()),
        ("Lean_MASLD_all", ((A.etiology == "MASLD") & (A.BMXBMI < 25)).to_numpy()),
        ("Lean_MASLD_Asian", ((A.etiology == "MASLD") & A.asian & (A.BMXBMI < 25)).to_numpy()),
    ]:
        lean_audit[lab] = {
            "n": int(mk.sum()),
            "masld_prev": strip(wprop(des_pool, (A.etiology == "MASLD").to_numpy().astype(float), mk)),
            "lsm8_prev": strip(wprop(des_pool, (A.lsm8 == 1).to_numpy().astype(float), mk)),
            "lsm12_prev": strip(wprop(des_pool, (A.lsm12 == 1).to_numpy().astype(float), mk)),
            "lsm15_prev": strip(wprop(des_pool, (A.lsm15 == 1).to_numpy().astype(float), mk)),
            "fib4_ge130_rate": strip(wprop(des_pool, (A.fib4 >= 1.30).to_numpy().astype(float), mk)),
            "safe_ge0_rate": strip(wprop(des_pool, (A.safe >= 0).to_numpy().astype(float), mk)),
        }
    R["lean_asian_audit"] = lean_audit

    # Exact survey-weighted ROC curve coordinates (60 quantile thresholds) for Figure 2A
    roc_curves = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        roc_curves[c] = {}
        for t in [12, 15]:
            y = (df[f"lsm{t}"] == 1).to_numpy()
            w = des.w
            wp, wn = w[y].sum(), w[~y].sum()
            roc_curves[c][f"lsm{t}"] = {}
            for nm, col in [("FIB-4", "fib4"), ("SAFE", "safe"), ("APRI", "apri"), ("NFS", "nfs")]:
                sc = df[col].to_numpy(float)
                qs = np.unique(np.concatenate([[-np.inf], np.quantile(sc, np.linspace(0, 1, 80)), [np.inf]]))
                fprs, tprs = [], []
                for thr in qs[::-1]:
                    pos = sc >= thr
                    fprs.append(float(w[pos & ~y].sum() / wn))
                    tprs.append(float(w[pos & y].sum() / wp))
                roc_curves[c][f"lsm{t}"][nm] = {"fpr": fprs, "tpr": tprs}
    R["roc_curves"] = roc_curves

    # ---------------- Equal referral capacity ----------------
    # Thresholds are locked in 2017-2020 and applied, unchanged, in 2021-2023.
    score_cols = {"FIB-4": "fib4", "SAFE": "safe", "APRI": "apri", "NFS": "nfs"}
    Sdev = strategies(dev)
    cap_targets = {
        "match_FIB4_ge_1.30": float(wprop(dv, Sdev["FIB-4 >=1.30"].astype(float))["est"]),
        "match_FIB4_gt_2.67": float(wprop(dv, Sdev["FIB-4 >2.67"].astype(float))["est"]),
        "fixed_20_percent": 0.20,
    }
    eqref = {}
    for cap_name, rate in cap_targets.items():
        frozen = {}
        achieved_dev = {}
        for nm, col in score_cols.items():
            thr, ach = match_referral_threshold(dev[col].to_numpy(), dv.w, rate)
            frozen[nm] = thr
            achieved_dev[nm] = ach
        block = {"target_referral_rate": rate, "frozen_threshold": frozen,
                 "derivation_achieved_referral_rate": achieved_dev, "validation": {}}
        for tgoal in [12, 15]:
            dis_v = (val[f"lsm{tgoal}"] == 1).to_numpy()
            allt = np.ones(len(val), bool)
            tests = {nm: (val[col].to_numpy(float) >= frozen[nm]) for nm, col in score_cols.items()}
            sens_reps = {nm: wprop(vv, tests[nm].astype(float), dis_v) for nm in score_cols}
            miss_reps = {nm: wprop(vv, (~tests[nm] & dis_v).astype(float)) for nm in score_cols}
            one = {}
            for nm in score_cols:
                met = binary_metrics(vv, tests[nm], dis_v, allt)
                nb_est, nb_reps = net_benefit(vv, tests[nm], dis_v, allt, 0.05)
                miss = miss_reps[nm]
                one[nm] = {
                    "threshold": frozen[nm],
                    "sensitivity": strip(sens_reps[nm]),
                    "specificity": strip(met["specificity"]),
                    "ppv": strip(met["ppv"]),
                    "referral_rate": strip(met["referral_rate"]),
                    "fnr": strip(met["fnr"]),
                    "missed_per_1000_screened": {
                        "est": miss["est"] * 1000.0, "se": miss["se"] * 1000.0,
                        "lo": miss["lo"] * 1000.0, "hi": miss["hi"] * 1000.0,
                        "n": miss["n"], "events": miss["events"],
                    },
                    "net_benefit_pt_0.05": ci_from(vv, nb_est, nb_reps),
                }
            for a, b in (("SAFE", "FIB-4"), ("NFS", "FIB-4"), ("NFS", "SAFE")):
                one[f"{a} minus {b} sensitivity"] = ci_from(
                    vv, sens_reps[a]["est"] - sens_reps[b]["est"], sens_reps[a]["reps"] - sens_reps[b]["reps"])
                one[f"{a} minus {b} missed_per_1000"] = ci_from(
                    vv, (miss_reps[a]["est"] - miss_reps[b]["est"]) * 1000.0,
                    (miss_reps[a]["reps"] - miss_reps[b]["reps"]) * 1000.0)
            block["validation"][f"lsm{tgoal}"] = one
        eqref[cap_name] = block
    # Alcohol recording, after MASLD is restricted to recorded low intake
    alc_rec = {}
    for c in CYCLES + ["pooled"]:
        df = A if c == "pooled" else sub[c]
        des = des_pool if c == "pooled" else des_c[c]
        alc_rec[c] = {
            "n": int(len(df)),
            "alcohol_unrecorded": strip(wprop(des, (df.alc_cat == "missing").to_numpy().astype(float))),
            "n_sld_alcohol_unrecorded": int((df.etiology == "SLD, alcohol unrecorded").sum()),
            "sld_alcohol_unrecorded": strip(wprop(des, (df.etiology == "SLD, alcohol unrecorded").to_numpy().astype(float))),
            "masld": strip(wprop(des, (df.etiology == "MASLD").to_numpy().astype(float))),
        }
    R["equal_referral_capacity"] = eqref
    R["alcohol_recording"] = alc_rec

    # ---------------- Sensitivity analyses ----------------
    sens = {}
    # (a) WTMEC2YR instead of WTPH2YR for 2021-2023
    alt = design_for(sub["2021-2023"], "w_mec")
    St = strategies(sub["2021-2023"])
    for t in [12, 15]:
        dis = (sub["2021-2023"][f"lsm{t}"] == 1).to_numpy()
        sens.setdefault("wtmec2yr_2021_2023", {})[f"lsm{t}"] = {s: strip(binary_metrics(alt, St[s], dis, np.ones(len(dis), bool))["fnr"]) for s in ["FIB-4 >=1.30", "SAFE >=0"]}
        sens["wtmec2yr_2021_2023"][f"lsm{t}_prevalence"] = strip(wprop(alt, dis.astype(float)))
    # (b) fasting 5-CMRF track (WTSAFPRP/WTSAF2YR)
    F = A[A.w_fast > 0].reset_index(drop=True)
    fd = {c: design_for(F[F.cycle == c].reset_index(drop=True), "w_fast") for c in CYCLES}
    fs = {c: F[F.cycle == c].reset_index(drop=True) for c in CYCLES}
    fast = {}
    for c in CYCLES:
        fast[c] = {"n": int(len(fs[c]))}
        for e in ["MASLD", "MetALD", "ALD", "Viral hepatitis", "Cryptogenic SLD", "SLD, alcohol unrecorded", "No SLD"]:
            fast[c][f"etiology_fast_{e}"] = strip(wprop(fd[c], (fs[c].etiology_fast == e).to_numpy().astype(float)))
            fast[c][f"etiology_primary_{e}_same_subsample"] = strip(wprop(fd[c], (fs[c].etiology == e).to_numpy().astype(float)))
        fast[c]["agreement_primary_vs_fasting_etiology"] = float(np.sum(fd[c].w * (fs[c].etiology == fs[c].etiology_fast)) / fd[c].w.sum())
        Sf = strategies(fs[c])
        for t in [12, 15]:
            dis = (fs[c][f"lsm{t}"] == 1).to_numpy()
            fast[c][f"lsm{t}"] = {s: strip(binary_metrics(fd[c], Sf[s], dis, np.ones(len(dis), bool))["fnr"]) for s in ["FIB-4 >=1.30", "FIB-4 age-adjusted", "SAFE >=0"]}
            fast[c][f"lsm{t}"]["prevalence"] = strip(wprop(fd[c], dis.astype(float)))
            masld = (fs[c].etiology_fast.isin(["MASLD", "MetALD"])).to_numpy()
            fast[c][f"lsm{t}_masld_metald_fib4_fnr"] = strip(binary_metrics(fd[c], Sf["FIB-4 >=1.30"], dis, masld)["fnr"])
    sens["fasting_5cmrf_track"] = fast
    # (c) CAP threshold for SLD
    capd = {}
    for c in CYCLES:
        for col in ["etiology_cap248", "etiology", "etiology_cap285"]:
            capd.setdefault(c, {})[col] = {e: strip(wprop(des_c[c], (sub[c][col] == e).to_numpy().astype(float))) for e in ["MASLD", "MetALD", "ALD", "No SLD"]}
    sens["cap_threshold"] = capd
    # (d) stricter IQR/M <=20% and M-probe only
    for lab, mask in [("iqrm_le20", A.iqrm <= 20), ("m_probe_only", ~A.probe_xl), ("excluding_viral", ~A.viral)]:
        Ax = A[mask].reset_index(drop=True)
        dx = design_for(Ax, "w_lab", pooled=True)
        Sx = strategies(Ax)
        ent = {"n": int(len(Ax))}
        for t in [12, 15]:
            dis = (Ax[f"lsm{t}"] == 1).to_numpy()
            ent[f"lsm{t}"] = {s: strip(binary_metrics(dx, Sx[s], dis, np.ones(len(dis), bool))["fnr"]) for s in ["FIB-4 >=1.30", "FIB-4 age-adjusted", "SAFE >=0"]}
            ent[f"lsm{t}_auroc"] = {nm: strip(wauc(dx, Ax[col].to_numpy(), dis)) for nm, col in [("FIB-4", "fib4"), ("SAFE", "safe")]}
        sens[lab] = ent
    R["sensitivity"] = sens

    (RES / "module12_results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    # console headline
    for c in CYCLES:
        for t in [12, 15]:
            m = diag[c][f"lsm{t}"]
            print(c, t, "FNR FIB4", round(m["FIB-4 >=1.30"]["fnr"]["est"] * 100, 1), "FNR SAFE", round(m["SAFE >=0"]["fnr"]["est"] * 100, 1),
                  "AUC FIB4", round(auc[c][f"lsm{t}"]["FIB-4"]["est"], 3), "SAFE", round(auc[c][f"lsm{t}"]["SAFE"]["est"], 3))
    print("drift", {k: (round(v["2017-2020"]["est"] * 100, 2), round(v["2021-2023"]["est"] * 100, 2), round(v["difference"]["p"], 4)) for k, v in drift.items()})
    print("std", {k: (round(v["std_difference"]["est"] * 100, 2), round(v["std_difference"]["p"], 3), v["share_of_crude_difference_explained_by_composition"]) for k, v in std.items()})


if __name__ == "__main__":
    main()
