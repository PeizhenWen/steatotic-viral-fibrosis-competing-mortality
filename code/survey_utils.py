#!/usr/bin/env python3
"""Shared complex-survey utilities for NHANES Liver Fibrosis Triage Study.

Design-based inference uses delete-one-PSU jackknife repeated replication within strata (JKn), which is
asymptotically equivalent to Taylor-series linearization for smooth statistics and extends naturally to
non-smooth statistics (AUROC, net benefit, NRI). Degrees of freedom = number of PSUs minus number of strata.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TINY = 1e-10


def clean(x):
    """SAS XPORT encodes exact zero as ~5e-79; map such values back to 0."""
    x = pd.to_numeric(x, errors="coerce")
    return x.where(~(x.abs() < TINY), 0.0)


def read_xpt(path, cols=None):
    df = pd.read_sas(path, format="xport")
    if cols is not None:
        df = df[[c for c in cols if c in df.columns]]
    for c in df.columns:
        if df[c].dtype != object:
            df[c] = clean(df[c])
    return df


class Design:
    """Stratified, clustered, weighted design with JKn replicate weights."""

    def __init__(self, w, strata, psu):
        self.w = np.asarray(w, dtype=float)
        st = np.asarray(strata)
        ps = np.asarray(psu)
        key = pd.Series([f"{a}|{b}" for a, b in zip(st, ps)])
        self.strata = st
        reps, coefs = [], []
        for h in pd.unique(st):
            in_h = st == h
            psus = pd.unique(key[in_h])
            nh = len(psus)
            if nh < 2:
                continue
            for p in psus:
                r = self.w.copy()
                drop = (key == p).to_numpy()
                r[drop] = 0.0
                r[in_h & ~drop] *= nh / (nh - 1.0)
                reps.append(r)
                coefs.append((nh - 1.0) / nh)
        self.rep = np.column_stack(reps)  # n x R
        self.coef = np.asarray(coefs)
        n_psu = len(pd.unique(key))
        n_str = len(pd.unique(st))
        self.df = max(n_psu - n_str, 1)

    def subset(self, mask):
        d = object.__new__(Design)
        m = np.asarray(mask, dtype=bool)
        d.w, d.rep, d.coef, d.df, d.strata = self.w[m], self.rep[m], self.coef, self.df, self.strata[m]
        return d

    def var(self, theta_full, theta_reps):
        theta_reps = np.asarray(theta_reps, dtype=float)
        ok = np.isfinite(theta_reps)
        return float(np.sum(self.coef[ok] * (theta_reps[ok] - theta_full) ** 2))

    def ci(self, theta_full, theta_reps, transform=None):
        se = np.sqrt(self.var(theta_full, theta_reps))
        t = stats.t.ppf(0.975, self.df)
        return theta_full, se, theta_full - t * se, theta_full + t * se


def _ratio(num_w, den_w):
    with np.errstate(invalid="ignore", divide="ignore"):
        return num_w / den_w


def wprop(design: Design, y, domain=None):
    """Weighted proportion of binary y within a domain; logit-transformed CI (bounded 0-1)."""
    y = np.asarray(y, dtype=float)
    dom = np.ones_like(y, dtype=bool) if domain is None else np.asarray(domain, dtype=bool)
    valid = dom & np.isfinite(y)
    yv = np.where(valid, y, 0.0)
    vv = valid.astype(float)
    est = _ratio(np.sum(design.w * yv), np.sum(design.w * vv))
    reps = _ratio(design.rep.T @ yv, design.rep.T @ vv)
    se = np.sqrt(design.var(est, reps))
    n_unw = int(valid.sum())
    n_evt = int((yv[valid] > 0.5).sum())
    t = stats.t.ppf(0.975, design.df)
    if 0 < est < 1 and se > 0:
        lg = np.log(est / (1 - est))
        sl = se / (est * (1 - est))
        lo, hi = 1 / (1 + np.exp(-(lg - t * sl))), 1 / (1 + np.exp(-(lg + t * sl)))
    else:
        lo, hi = max(0.0, est - t * se), min(1.0, est + t * se)
    return {"est": float(est), "se": float(se), "lo": float(lo), "hi": float(hi), "n": n_unw, "events": n_evt,
            "reps": reps}


def wauc_vec(score, y, w):
    """Weighted AUROC (ties count 0.5)."""
    s = np.asarray(score, float)
    y = np.asarray(y, bool)
    w = np.asarray(w, float)
    ok = np.isfinite(s) & (w > 0)
    s, y, w = s[ok], y[ok], w[ok]
    wp, wn = w[y].sum(), w[~y].sum()
    if wp <= 0 or wn <= 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    uniq, idx = np.unique(s, return_index=True)
    bounds = list(idx) + [len(s)]
    cum_neg = 0.0
    num = 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        yy, ww = y[a:b], w[a:b]
        pos_w = ww[yy].sum()
        neg_w = ww[~yy].sum()
        num += pos_w * (cum_neg + 0.5 * neg_w)
        cum_neg += neg_w
    return num / (wp * wn)


def wauc(design: Design, score, y, domain=None):
    dom = np.ones(len(score), bool) if domain is None else np.asarray(domain, bool)
    s = np.asarray(score, float)[dom]
    yy = np.asarray(y, bool)[dom]
    est = wauc_vec(s, yy, design.w[dom])
    reps = np.array([wauc_vec(s, yy, design.rep[dom, r]) for r in range(design.rep.shape[1])])
    _, se, lo, hi = design.ci(est, reps)
    return {"est": float(est), "se": float(se), "lo": float(lo), "hi": float(min(hi, 1.0)), "reps": reps,
            "n": int(dom.sum()), "events": int(yy.sum())}


def p_from_reps(design: Design, est, reps, null=0.0):
    """Two-sided survey t test. Use null=1 for ratios, calibration slopes, and standardized prevalence ratios."""
    se = np.sqrt(design.var(est, reps))
    if se == 0 or not np.isfinite(se):
        return float("nan")
    t = (est - null) / se
    return float(2 * stats.t.sf(abs(t), design.df))


def wlogit(X, y, w, maxit=50):
    """Weighted logistic regression by IRLS; returns coefficients."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    beta = np.zeros(X.shape[1])
    for _ in range(maxit):
        eta = X @ beta
        p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        W = w * p * (1 - p)
        z = eta + (y - p) / np.maximum(p * (1 - p), 1e-12)
        XtW = X.T * W
        try:
            nb = np.linalg.solve(XtW @ X + 1e-9 * np.eye(X.shape[1]), XtW @ z)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(nb - beta)) < 1e-9:
            beta = nb
            break
        beta = nb
    return beta


def fmt_ci(d, scale=100.0, nd=1):
    return f"{d['est']*scale:.{nd}f} ({d['lo']*scale:.{nd}f}-{d['hi']*scale:.{nd}f})"
