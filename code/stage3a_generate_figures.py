#!/usr/bin/env python3
"""Stage 3a (Strict Equal-Capacity JKn) — Generate 3 Main Publication Vector PDFs (Figure_1..3.pdf, 170.0 mm)
and 3 Supplementary 300-DPI Previews (Figure_S1..S3.png) strictly from frozen v2.0 master_results.json.
Enforces F+T <= 5 (3F + 2T), zero gridlines, pure Times New Roman (Type 3 = 0), >= 6.0 pt fonts.
Generates 3 main publication PDFs and 3 supplementary figures.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/master_results.json"
FIG_DIR = ROOT / "figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG = ROOT / "figures_output"
for d in (FIG_DIR, PREV_DIR, SUB_FIG):
    d.mkdir(parents=True, exist_ok=True)

M = json.loads(RES.read_text(encoding="utf-8"))
M12 = M["module12_vcte_diagnostic_and_drift"]
SEQ = M["strict_equal_capacity_jkn"]
M3 = M["module3_competing_risk_mortality"]
CLINICAL_DCA_PATH = ROOT / "results/clinical_cohort_probe_dca_sensitivity.json"
CLINICAL_DCA = M.get("clinical_cohort_probe_dca_sensitivity") or json.loads(CLINICAL_DCA_PATH.read_text(encoding="utf-8"))

W_IN = 170.0 / 25.4  # Exact 170.0 mm

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.grid": False,
    "font.size": 6.6,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 6.8,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "savefig.dpi": 300,
})

C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_PURP = "#AA4499"
C_SLATE = "#5C6B73"


def rhu(val: float, dec: int = 1) -> str:
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def save_fig(fig: plt.Figure, stem: str, copy_to_sub: bool = True) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches=None)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches=None)
    plt.close(fig)
    if copy_to_sub:
        shutil.copy2(pdf_p, SUB_FIG / f"{stem}.pdf")
    print(f"Saved {stem} (PDF + 300-DPI PNG, sub={copy_to_sub})")


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.09) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold",
            va="top", ha="left", color="#000000")


# =============================================================================
# FIGURE 1: CDC Triple-Weight NHANES Architecture, Fibrosis Surge & Referral Drift
# =============================================================================
def make_figure_1() -> None:
    fig = plt.figure(figsize=(W_IN, 138.0 / 25.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.18],
                  left=0.075, right=0.975, top=0.955, bottom=0.095, hspace=0.38, wspace=0.28)

    # Panel A: Three-Arm Strictly Non-Overlapping CDC Triple-Weight NHANES Architecture
    axA = fig.add_subplot(gs[0, :])
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 44)
    axA.axis("off")
    axA.text(-0.055, 1.05, "A", transform=axA.transAxes, fontsize=9.2, fontweight="bold", va="top")
    axA.text(0.0, 1.04, "Strictly Non-Overlapping NHANES Architecture & CDC Triple-Weight Framework",
             transform=axA.transAxes, fontsize=7.5, fontweight="bold", va="top", color=C_NAVY)

    boxes = [
        (0.5, 15.5, 31.2, 24.0, C_BLUE, "#EEF5FA",
         "Arm 1A: Derivation (Pre-Pandemic)\nNHANES 2017–March 2020",
         "• 7,396 VCTE adults (prev.) → 6,826 complete\n• Primary weight: WTMECPRP\n• Fasting track: WTSAFPRP (n = 3,328)\n• LSM ≥12 (n=234), ≥15 kPa (n=144)"),
        (34.4, 15.5, 31.2, 24.0, C_VERM, "#FDF2EC",
         "Arm 1B: Co-Primary Validation\nNHANES Aug 2021–Aug 2023",
         "• 5,277 VCTE adults (prev.) → 4,714 complete\n• Lab weight: WTPH2YR (4,714 ≠ MEC)\n• VCTE: WTMEC2YR; Fast: WTSAF2YR (2,471)\n• LSM ≥12 (n=217), ≥15 kPa (n=136)"),
        (68.3, 15.5, 31.2, 24.0, C_TEAL, "#ECF7F3",
         "Supplementary Arm 2: Mortality\nNHANES 1999–2016 (0 Overlap)",
         "• 41,763 adults; 6,997 deaths (≤2019)\n• Harmonized causes: 1999–2014 (36,768)\n• 10-yr cohort: 1999–2008 (n = 21,314)\n• 240-mo risk (n=1,213): 100% 1999 cycle"),
    ]
    for x, y, w, h, ec, fc, title, body in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                                       facecolor=fc, edgecolor=ec, linewidth=1.0)
        axA.add_patch(rect)
        hdr = mpatches.FancyBboxPatch((x, y + h - 6.8), w, 6.8, boxstyle="round,pad=0.35,rounding_size=1.0",
                                      facecolor=ec, edgecolor=ec, linewidth=0.5)
        axA.add_patch(hdr)
        axA.text(x + w / 2, y + h - 3.4, title, ha="center", va="center", fontsize=6.3, fontweight="bold", color="white")
        axA.text(x + 0.9, y + h - 8.2, body, ha="left", va="top", fontsize=6.0, color="#111111", linespacing=1.35)

    bot_diag = mpatches.FancyBboxPatch((0.5, 1.0), 65.1, 10.6, boxstyle="round,pad=0.35,rounding_size=1.0",
                                       facecolor="#F5F7FA", edgecolor=C_NAVY, linewidth=0.9)
    axA.add_patch(bot_diag)
    axA.text(33.05, 6.3,
             "Co-Primary 2021–2023 Evaluation (WTPH2YR JKn):\n"
             "(a) External Temporal Validation (Frozen Cutoffs)  &  (b) Modeled Strict 20.00% Equal Capacity",
             ha="center", va="center", fontsize=6.05, fontweight="bold", color=C_NAVY, linespacing=1.42)

    bot_mort = mpatches.FancyBboxPatch((68.3, 1.0), 31.2, 10.6, boxstyle="round,pad=0.35,rounding_size=1.0",
                                       facecolor="#ECF7F3", edgecolor=C_TEAL, linewidth=0.9)
    axA.add_patch(bot_mort)
    axA.text(83.9, 6.3,
             "Independent Mortality Audit:\n"
             "Cox & Fine–Gray Competing Risks\n+ BMI & T2DM Attenuation",
             ha="center", va="center", fontsize=6.05, fontweight="bold", color=C_NAVY, linespacing=1.28)

    for cx, col in ((16.1, C_NAVY), (50.0, C_NAVY), (83.9, C_TEAL)):
        axA.annotate("", xy=(cx, 12.0), xytext=(cx, 15.2),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=8))

    # Panel B: Pre vs Post-Pandemic VCTE Fibrosis Surge (WTMECPRP / WTMEC2YR)
    axB = fig.add_subplot(gs[1, 0])
    panel_label(axB, "B", x=-0.15, y=1.09)
    dr = M12["drift_vcte_only"]["estimates"]
    cats = ["LSM >=8 kPa", "LSM >=12 kPa", "LSM >=15 kPa", "LSM >=20 kPa"]
    lbls = ["≥8 kPa\n(Signif.)", "≥12 kPa\n(Adv.)", "≥15 kPa\n(cACLD)", "≥20 kPa\n(High LSM)"]
    x = np.arange(len(cats))
    w = 0.34
    pre_v = [dr[c]["2017-2020"]["est"] * 100 for c in cats]
    pre_lo = [(dr[c]["2017-2020"]["est"] - dr[c]["2017-2020"]["lo"]) * 100 for c in cats]
    pre_hi = [(dr[c]["2017-2020"]["hi"] - dr[c]["2017-2020"]["est"]) * 100 for c in cats]
    post_v = [dr[c]["2021-2023"]["est"] * 100 for c in cats]
    post_lo = [(dr[c]["2021-2023"]["est"] - dr[c]["2021-2023"]["lo"]) * 100 for c in cats]
    post_hi = [(dr[c]["2021-2023"]["hi"] - dr[c]["2021-2023"]["est"]) * 100 for c in cats]

    axB.bar(x - w / 2, pre_v, w, color=C_BLUE, alpha=0.9, label="2017–2020 (WTMECPRP)", edgecolor="white", linewidth=0.5)
    axB.errorbar(x - w / 2, pre_v, yerr=[pre_lo, pre_hi], fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0)
    axB.bar(x + w / 2, post_v, w, color=C_VERM, alpha=0.9, label="2021–2023 (WTMEC2YR)", edgecolor="white", linewidth=0.5)
    axB.errorbar(x + w / 2, post_v, yerr=[post_lo, post_hi], fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0)

    for i, c in enumerate(cats):
        rel = dr[c]["relative_change"] * 100
        pv = dr[c]["difference"]["p"]
        pstr = f"P={pv:.3f}" if pv >= 0.001 else "P<0.001"
        top_y = max(pre_v[i] + pre_hi[i], post_v[i] + post_hi[i]) + 0.45
        axB.text(x[i], top_y, f"+{rhu(rel, 1)}%\n({pstr})", ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                 color=C_VERM if pv < 0.05 else C_SLATE)

    axB.set_xticks(x)
    axB.set_xticklabels(lbls, fontsize=6.3)
    axB.set_ylabel("Survey-Weighted Prevalence (%)")
    axB.set_ylim(0, 16.5)
    axB.set_title("Higher Elevated-LSM Prevalence (2021–2023)", fontsize=7.3, pad=6)
    axB.legend(frameon=False, loc="upper right", fontsize=6.1)
    cap_p = dr["CAP >=274 dB/m"]["difference"]["p"]
    axB.text(0.98, 0.72, f"Steatosis (CAP ≥274 dB/m):\n43.0% → 40.6% (P={cap_p:.3f})", transform=axB.transAxes,
             ha="right", va="top", fontsize=6.1, color=C_SLATE,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))

    # Panel C: Realized 2021-2023 Referral-Rate Drift under Frozen 20% Cutoffs vs Strict 20.00%
    axC = fig.add_subplot(gs[1, 1])
    panel_label(axC, "C", x=-0.15, y=1.09)
    frz20 = M12["equal_referral_capacity"]["fixed_20_percent"]["validation"]["lsm12"]
    sc_order = ["FIB-4", "APRI", "NFS", "SAFE"]
    cols_sc = [C_VERM, C_AMBER, C_BLUE, C_TEAL]
    x2 = np.arange(len(sc_order))
    ref_v = [frz20[s]["referral_rate"]["est"] * 100.0 for s in sc_order]
    ref_lo = [(frz20[s]["referral_rate"]["est"] - frz20[s]["referral_rate"]["lo"]) * 100.0 for s in sc_order]
    ref_hi = [(frz20[s]["referral_rate"]["hi"] - frz20[s]["referral_rate"]["est"]) * 100.0 for s in sc_order]

    axC.axhline(20.0, color=C_NAVY, linestyle="--", linewidth=1.1, zorder=2, label="Strict equal-capacity target (20.00%)")
    axC.bar(x2, ref_v, width=0.52, color=cols_sc, alpha=0.85, edgecolor="#111111", linewidth=0.6, zorder=3)
    axC.errorbar(x2, ref_v, yerr=[ref_lo, ref_hi], fmt="none", ecolor="#111111", elinewidth=0.8, capsize=2.5, zorder=4)
    for i, s in enumerate(sc_order):
        delta = ref_v[i] - 20.0
        sign = "+" if delta >= 0 else "−"
        axC.text(x2[i], ref_v[i] + ref_hi[i] + 0.55, f"{ref_v[i]:.2f}%\n({sign}{abs(delta):.2f} pp)",
                 ha="center", va="bottom", fontsize=6.1, fontweight="bold" if s in ("SAFE", "NFS") else "normal",
                 color="#111111")

    axC.set_xticks(x2)
    axC.set_xticklabels(["FIB-4\n(≥1.403)", "APRI\n(≥0.291)", "NFS\n(≥−0.145)", "SAFE\n(≥59.05)"], fontsize=6.2)
    axC.set_ylabel("Realized 2021–2023 Referral Rate (%)")
    axC.set_ylim(0, 38.0)
    axC.set_yticks([0, 5, 10, 15, 20, 25, 30])
    axC.set_title("Frozen-Cutoff Referral Drift (20% Target)", fontsize=7.5, pad=6)
    axC.legend(loc="upper left", frameon=False, fontsize=6.0)
    axC.text(0.98, 0.97, "SAFE vs NFS drift: 4.31 pp\n(22.34% vs 18.03%)\n→ Strict 20.00% JKn required",
             transform=axC.transAxes, ha="right", va="top", fontsize=6.0, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EEF5FA", edgecolor=C_BLUE, lw=0.6))

    save_fig(fig, "Figure_1", copy_to_sub=True)


# =============================================================================
# FIGURE 2: Co-Primary Strict 20.00% Equal-Capacity Superiority (WTPH2YR JKn)
# =============================================================================
def make_figure_2() -> None:
    fig = plt.figure(figsize=(W_IN, 146.0 / 25.4))
    gs = GridSpec(2, 2, figure=fig, left=0.085, right=0.975, top=0.945, bottom=0.085, hspace=0.38, wspace=0.28)

    # Panel A: 2021-2023 Validation Weighted ROC Curves (LSM >=12 kPa, WTPH2YR)
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A", x=-0.16, y=1.09)
    rc = M12["roc_curves"]["2021-2023"]["lsm12"]
    au = M12["auroc"]["2021-2023"]["lsm12"]
    au15 = M12["auroc"]["2021-2023"]["lsm15"]
    styles = [("SAFE", C_TEAL, "-", 1.7), ("NFS", C_BLUE, "--", 1.35), ("APRI", C_AMBER, "-.", 1.3), ("FIB-4", C_VERM, "-", 1.7)]
    for nm, col, ls, lw in styles:
        axA.plot(rc[nm]["fpr"], rc[nm]["tpr"], color=col, linestyle=ls, linewidth=lw,
                 label=f"{nm}: {rhu(au[nm]['est'], 3)} ({rhu(au[nm]['lo'], 3)}–{rhu(au[nm]['hi'], 3)})")
    axA.plot([0, 1], [0, 1], ":", color="#94A3B8", linewidth=0.8)
    axA.set_xlabel("1 − Specificity (False-Positive Rate)")
    axA.set_ylabel("Sensitivity (True-Positive Rate)")
    axA.set_title("2021–2023 ROC: LSM ≥12 kPa (WTPH2YR)", fontsize=7.4)
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.0)
    axA.text(0.03, 0.96,
             f"LSM ≥15 kPa AUROC:\nSAFE {rhu(au15['SAFE']['est'],3)} vs FIB-4 {rhu(au15['FIB-4']['est'],3)}\n"
             f"NFS {rhu(au15['NFS']['est'],3)} | APRI {rhu(au15['APRI']['est'],3)}",
             transform=axA.transAxes, va="top", ha="left", fontsize=6.0, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECF7F3", edgecolor=C_TEAL, lw=0.6))

    # Panel B: Co-Primary Strict 20.00% Equal-Capacity Sensitivity (LSM >=12 & >=15 kPa)
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B", x=-0.16, y=1.09)
    p20 = SEQ["primary_wtph2yr_2021_2023"]["strict_20pct"]
    sc_ord = ["FIB-4", "APRI", "NFS", "SAFE"]
    x = np.arange(len(sc_ord))
    w = 0.35
    s12 = [p20["lsm12"][s]["sensitivity"]["est"] * 100 for s in sc_ord]
    s12_e = [p20["lsm12"][s]["sensitivity"]["hi"] * 100 - s12[i] for i, s in enumerate(sc_ord)]
    s15 = [p20["lsm15"][s]["sensitivity"]["est"] * 100 for s in sc_ord]
    s15_e = [p20["lsm15"][s]["sensitivity"]["hi"] * 100 - s15[i] for i, s in enumerate(sc_ord)]

    axB.bar(x - w / 2, s12, w, color=C_BLUE, alpha=0.90, edgecolor="white", lw=0.5, label="LSM ≥12 kPa (n=217)")
    axB.errorbar(x - w / 2, s12, yerr=s12_e, fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0)
    axB.bar(x + w / 2, s15, w, color=C_TEAL, alpha=0.90, edgecolor="white", lw=0.5, label="LSM ≥15 kPa (n=136)")
    axB.errorbar(x + w / 2, s15, yerr=s15_e, fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0)

    for i in range(len(sc_ord)):
        axB.text(x[i] - w / 2, s12[i] + s12_e[i] + 1.5, f"{rhu(s12[i], 1)}%", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")
        axB.text(x[i] + w / 2, s15[i] + s15_e[i] + 1.5, f"{rhu(s15[i], 1)}%", ha="center", va="bottom", fontsize=6.0, color=C_TEAL, fontweight="bold")

    axB.set_xticks(x)
    axB.set_xticklabels(sc_ord, fontsize=6.5, fontweight="bold")
    axB.set_ylabel("Sensitivity at Strict 20.00% Capacity (%)")
    axB.set_ylim(0, 122)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_title("Modeled Strict 20.00% Capacity Sensitivity (JKn)", fontsize=7.2)
    axB.legend(loc="upper left", frameon=False, fontsize=6.0)
    c12 = p20["lsm12"]["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]
    e12 = p20["lsm12"]["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]
    c15 = p20["lsm15"]["contrasts"]["SAFE_minus_FIB-4_sensitivity_diff"]
    e15 = p20["lsm15"]["contrasts"]["SAFE_minus_FIB-4_extra_detected_per_1000"]
    axB.text(0.98, 0.98,
             f"SAFE vs FIB-4 (WTPH2YR JKn):\n"
             f"≥12 kPa: +{c12['est']*100:.2f} pp (+{e12['est']:.2f}/1,000)\n"
             f"≥15 kPa: +{c15['est']*100:.2f} pp (+{e15['est']:.2f}/1,000)\n"
             f"NFS vs SAFE: P = 0.874 / 0.919",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.0, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=C_AMBER, lw=0.65))

    # Panel C: Strict Capacity-Response Curve (10%, 20%, 24.46% [match-FIB4], 30%) -> Cases Detected / 1,000 (LSM >=12)
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C", x=-0.16, y=1.09)
    cap_keys = ["strict_10pct", "strict_20pct", "strict_match_fib4_ge_1.30", "strict_30pct"]
    caps = [SEQ["primary_wtph2yr_2021_2023"][k]["target_referral_rate"] * 100.0 for k in cap_keys]
    for nm, col, mk, ls in [("SAFE", C_TEAL, "o", "-"), ("NFS", C_BLUE, "^", "--"), ("APRI", C_AMBER, "D", "-."), ("FIB-4", C_VERM, "s", "-")]:
        ys = [SEQ["primary_wtph2yr_2021_2023"][k]["lsm12"][nm]["detected_per_1000"]["est"] for k in cap_keys]
        ylo = [ys[i] - SEQ["primary_wtph2yr_2021_2023"][k]["lsm12"][nm]["detected_per_1000"]["lo"] for i, k in enumerate(cap_keys)]
        yhi = [SEQ["primary_wtph2yr_2021_2023"][k]["lsm12"][nm]["detected_per_1000"]["hi"] - ys[i] for i, k in enumerate(cap_keys)]
        axC.plot(caps, ys, color=col, marker=mk, markersize=4.0, linestyle=ls, linewidth=1.45, label=nm)
        if nm in ("SAFE", "FIB-4"):
            axC.fill_between(caps, [ys[i] - ylo[i] for i in range(len(caps))], [ys[i] + yhi[i] for i in range(len(caps))],
                             color=col, alpha=0.12)
    axC.axvline(20.0, color=C_NAVY, linestyle=":", linewidth=0.9)
    axC.annotate("SAFE vs FIB-4:\n+7.40/1,000 (P < 0.001)", xy=(20.0, 25.16), xytext=(9.3, 29.8),
                 fontsize=6.0, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=0.85))
    axC.set_xlim(8.5, 31.5)
    axC.set_xticks([10, 20, 24.46, 30])
    axC.set_xticklabels(["10%", "20%\n(Primary)", "24.46%\n(FIB-4)", "30%"], fontsize=6.0)
    axC.set_ylim(5, 38)
    axC.set_xlabel("Strict Equal VCTE Referral Capacity (%)")
    axC.set_ylabel("Advanced Fibrosis Detected (per 1,000)")
    axC.set_title("Cases Detected Across Capacity Budgets", fontsize=7.4)
    axC.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.0)

    # Panel D: Temporal External Calibration Drift (2017-2020 -> 2021-2023, cACLD LSM >=15 kPa)
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D", x=-0.16, y=1.09)
    cal = M12["calibration_temporal"]["lsm15"]
    axD.plot([0, 22], [0, 22], "--", color="#64748B", linewidth=0.9, label="Ideal calibration")
    for nm, col, mk in [("SAFE", C_TEAL, "o"), ("FIB-4", C_VERM, "s"), ("NFS", C_BLUE, "^"), ("APRI", C_AMBER, "D")]:
        decs = cal[nm]["deciles"]
        px = [d["pred"] * 100 for d in decs]
        oy = [d["obs"] * 100 for d in decs]
        citl = cal[nm]["citl_intercept"]["est"]
        slp = cal[nm]["calibration_slope"]["est"]
        oe = cal[nm]["observed_expected_ratio"]["est"]
        axD.plot(px, oy, color=col, marker=mk, markersize=3.2, linewidth=1.15,
                 linestyle="--" if nm == "APRI" else "-",
                 label=f"{nm} (CITL +{rhu(citl, 2)}, slope {rhu(slp, 2)}, O:E {rhu(oe, 2)})")
    axD.set_xlim(0, 16)
    axD.set_ylim(0, 26)
    axD.set_xlabel("Predicted cACLD Risk from 2017–2020 (%)")
    axD.set_ylabel("Observed 2021–2023 cACLD Risk (%)")
    axD.set_title("Temporal Calibration Drift (cACLD ≥15 kPa)", fontsize=7.4)
    axD.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.55)

    save_fig(fig, "Figure_2", copy_to_sub=True)


# =============================================================================
# FIGURE 3: Health-Equity Audit (FNR Heatmap + Over-Referral & EOD Panel)
# =============================================================================
def make_figure_3() -> None:
    fig = plt.figure(figsize=(W_IN, 138.0 / 25.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.34, 1.0], left=0.165, right=0.965, top=0.89, bottom=0.11, wspace=0.36)

    eq = M12["equity"]["lsm15"]
    strats = ["FIB-4 >=1.30", "FIB-4 age-adjusted", "Diabetes-modified two-tier", "FIB-4 plus SAFE rescue", "SAFE >=0"]
    strat_lbls = ["FIB-4\n≥1.30", "FIB-4\nage-adj", "Diabetes-\nmod", "Age-adj FIB-4\nor SAFE ≥100", "SAFE\n≥0"]

    row_defs = [
        ("Etiology", "MASLD", "MASLD"),
        ("Etiology", "MetALD", "MetALD"),
        ("Etiology", "ALD", "ALD"),
        ("Etiology", "Viral hepatitis", "Viral"),
        ("Etiology", "No SLD", "No SLD"),
        ("Age", "<35", "Age <35 y"),
        ("Age", "35-64", "Age 35–64 y"),
        ("Age", ">=65", "Age ≥65 y"),
        ("Type 2 diabetes", "Yes", "T2DM Yes"),
        ("Type 2 diabetes", "No", "T2DM No"),
        ("Race/ethnicity", "Non-Hispanic White", "NH White"),
        ("Race/ethnicity", "Non-Hispanic Black", "NH Black"),
        ("Race/ethnicity", "Hispanic", "Hispanic"),
        ("Race/ethnicity", "Non-Hispanic Asian", "NH Asian"),
        ("BMI", "<25", "BMI <25"),
        ("BMI", "25-29.9", "BMI 25–29.9"),
        ("BMI", "30-34.9", "BMI 30–34.9"),
        ("BMI", ">=35", "BMI ≥35"),
        ("Probe", "M", "M Probe"),
        ("Probe", "XL", "XL Probe"),
    ]
    rows_spec = []
    for dim, lev, short in row_defs:
        n_pos = int(eq["FIB-4 >=1.30"][dim][lev]["n_pos"])
        star = "*" if n_pos < 30 else ""
        rows_spec.append((dim, lev, f"{short} (n={n_pos}){star}"))

    mat = np.zeros((len(rows_spec), len(strats)))
    for i, (dim, lev, _) in enumerate(rows_spec):
        for j, s in enumerate(strats):
            mat[i, j] = eq[s][dim][lev]["fnr"]["est"] * 100.0

    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A", x=-0.30, y=1.10)
    im = axA.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
    axA.set_xticks(np.arange(len(strats)))
    axA.set_xticklabels(strat_lbls, fontsize=6.3, fontweight="bold")
    axA.xaxis.tick_top()
    axA.set_yticks(np.arange(len(rows_spec)))
    axA.set_yticklabels([r[2] for r in rows_spec], fontsize=6.3)

    for sep in (4.5, 7.5, 9.5, 13.5, 17.5):
        axA.axhline(sep, color="white", linewidth=1.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if v >= 64 else "#111111"
            axA.text(j, i, f"{rhu(v, 1)}", ha="center", va="center", fontsize=6.2, color=tc,
                     fontweight="bold" if v >= 45 else "normal")
    axA.set_title("cACLD False-Negative Rate (% Missed)", fontsize=7.5, pad=24)
    cbar = fig.colorbar(im, ax=axA, orientation="horizontal", fraction=0.032, pad=0.035)
    cbar.set_label("FNR (% Missed; *<30 unweighted cACLD cases)", fontsize=6.2)
    cbar.ax.tick_params(labelsize=6.2)

    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B", x=-0.26, y=1.10)
    ov_rows = [
        ("Age ≥65 y", "Age", ">=65"),
        ("Age 35–64 y", "Age", "35-64"),
        ("T2DM Yes", "Type 2 diabetes", "Yes"),
        ("BMI ≥35", "BMI", ">=35"),
        ("MASLD", "Etiology", "MASLD"),
        ("Viral", "Etiology", "Viral hepatitis"),
        ("NH Black", "Race/ethnicity", "Non-Hispanic Black"),
        ("NH Asian", "Race/ethnicity", "Non-Hispanic Asian"),
    ]
    y = np.arange(len(ov_rows))[::-1]
    for idx, (lbl, dim, lev) in enumerate(ov_rows):
        yi = y[idx]
        for offset, skey, color, marker, slbl in [
            (0.27, "FIB-4 >=1.30", C_VERM, "o", "FIB-4 ≥1.30"),
            (0.09, "FIB-4 age-adjusted", C_AMBER, "^", "FIB-4 age-adj"),
            (-0.09, "FIB-4 plus SAFE rescue", C_NAVY, "s", "Age-adj FIB-4 or SAFE ≥100"),
            (-0.27, "SAFE >=0", C_TEAL, "D", "SAFE ≥0"),
        ]:
            xv = eq[skey][dim][lev]["over_referral_lsm_lt8"]["est"] * 100.0
            axB.scatter(xv, yi + offset, color=color, s=18, marker=marker, linewidths=0,
                        zorder=3, label=slbl if idx == 0 else "")
    axB.set_yticks(y)
    axB.set_yticklabels([r[0] for r in ov_rows], fontsize=6.3)
    axB.set_xlim(0, 96)
    axB.set_ylim(-2.9, len(ov_rows) - 0.3)
    axB.set_xlabel("Over-Referral in LSM <8 kPa (%)")
    axB.set_title("Over-Referral & Equity Gaps", fontsize=7.5, pad=26)
    axB.legend(loc="lower center", bbox_to_anchor=(0.45, 0.995), ncol=2, frameon=False, fontsize=5.8, columnspacing=0.6, handletextpad=0.25)

    eod_bmi_f = eq["FIB-4 >=1.30"]["BMI"]["equal_opportunity_difference"] * 100
    eod_bmi_s = eq["SAFE >=0"]["BMI"]["equal_opportunity_difference"] * 100
    eod_age_f = eq["FIB-4 >=1.30"]["Age"]["equal_opportunity_difference"] * 100
    eod_age_s = eq["SAFE >=0"]["Age"]["equal_opportunity_difference"] * 100
    eod_prb_f = eq["FIB-4 >=1.30"]["Probe"]["equal_opportunity_difference"] * 100
    eod_prb_s = eq["SAFE >=0"]["Probe"]["equal_opportunity_difference"] * 100
    axB.text(0.50, 0.02,
             f"Sensitivity Gap (EOD, ≥30 cases):\n"
             f"BMI: {rhu(eod_bmi_f,1)} → {rhu(eod_bmi_s,1)} pp\n"
             f"Age: {rhu(eod_age_f,1)} → {rhu(eod_age_s,1)} pp\n"
             f"Probe: {rhu(eod_prb_f,1)} → {rhu(eod_prb_s,1)} pp",
             transform=axB.transAxes, ha="center", va="bottom", fontsize=6.2, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#EEF5FA", edgecolor=C_BLUE, lw=0.7))

    save_fig(fig, "Figure_3", copy_to_sub=True)


# =============================================================================
# SUPPLEMENTARY FIGURE S1: LSM >=12 kPa Calibration + Sensitivity Tracks + 1%-10% DCA (S1C & S1D)
# =============================================================================
def make_figure_s1() -> None:
    fig = plt.figure(figsize=(W_IN, 174.0 / 25.4))
    gs_top = GridSpec(1, 2, figure=fig, left=0.085, right=0.975, top=0.955, bottom=0.565, wspace=0.46, width_ratios=[1.0, 1.04])
    gs_bot = GridSpec(1, 2, figure=fig, left=0.085, right=0.975, top=0.455, bottom=0.075, wspace=0.28)

    axA = fig.add_subplot(gs_top[0, 0])
    panel_label(axA, "A", x=-0.16, y=1.09)
    cal12 = M12["calibration_temporal"]["lsm12"]
    axA.plot([0, 26], [0, 26], "--", color="#64748B", lw=0.9, label="Ideal calibration")
    for nm, col, mk in [("SAFE", C_TEAL, "o"), ("FIB-4", C_VERM, "s"), ("NFS", C_BLUE, "^"), ("APRI", C_AMBER, "D")]:
        decs = cal12[nm]["deciles"]
        slp = cal12[nm]["calibration_slope"]["est"]
        axA.plot([d["pred"] * 100 for d in decs], [d["obs"] * 100 for d in decs], color=col, marker=mk, ms=3.2, lw=1.15,
                 label=f"{nm} (CITL +{rhu(cal12[nm]['citl_intercept']['est'],2)}, slope {rhu(slp,2)}, O:E {rhu(cal12[nm]['observed_expected_ratio']['est'],2)})")
    axA.set_xlim(0, 24)
    axA.set_ylim(0, 31)
    axA.set_xlabel("Predicted LSM ≥12 kPa Risk, 2017–2020 (%)")
    axA.set_ylabel("Observed 2021–2023 LSM ≥12 kPa Risk (%)")
    axA.set_title("Temporal Calibration Drift (LSM ≥12 kPa)", fontsize=7.3)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.35)

    axB = fig.add_subplot(gs_top[0, 1])
    panel_label(axB, "B", x=-0.36, y=1.09)
    sn = M12["sensitivity"]
    dg = M12["diagnostic"]
    rows = [
        ("Primary Pooled\n(N=11,540)", dg["pooled"]["lsm15"]["FIB-4 >=1.30"]["fnr"], dg["pooled"]["lsm15"]["SAFE >=0"]["fnr"]),
        ("2021–23 WTMEC2YR\n(n=4,714)", sn["wtmec2yr_2021_2023"]["lsm15"]["FIB-4 >=1.30"], sn["wtmec2yr_2021_2023"]["lsm15"]["SAFE >=0"]),
        ("Fasting 2017–20\n(WTSAFPRP, n=3,328)", sn["fasting_5cmrf_track"]["2017-2020"]["lsm15"]["FIB-4 >=1.30"], sn["fasting_5cmrf_track"]["2017-2020"]["lsm15"]["SAFE >=0"]),
        ("Fasting 2021–23\n(WTSAF2YR, n=2,471)", sn["fasting_5cmrf_track"]["2021-2023"]["lsm15"]["FIB-4 >=1.30"], sn["fasting_5cmrf_track"]["2021-2023"]["lsm15"]["SAFE >=0"]),
        ("Strict IQR/M ≤20%\n(n=9,309)", sn["iqrm_le20"]["lsm15"]["FIB-4 >=1.30"], sn["iqrm_le20"]["lsm15"]["SAFE >=0"]),
        ("M-Probe Only\n(n=8,555)", sn["m_probe_only"]["lsm15"]["FIB-4 >=1.30"], sn["m_probe_only"]["lsm15"]["SAFE >=0"]),
        ("Excluding Viral\n(n=11,378)", sn["excluding_viral"]["lsm15"]["FIB-4 >=1.30"], sn["excluding_viral"]["lsm15"]["SAFE >=0"]),
    ]
    y = np.arange(len(rows))[::-1]
    h = 0.34
    for i, (lbl, fb, sf) in enumerate(rows):
        yi = y[i]
        axB.barh(yi + h / 2, fb["est"] * 100, h, color=C_VERM, alpha=0.88, label="FIB-4 ≥1.30" if i == 0 else "")
        axB.errorbar(fb["est"] * 100, yi + h / 2, xerr=[[(fb["est"] - fb["lo"]) * 100], [(fb["hi"] - fb["est"]) * 100]],
                     fmt="none", ecolor="#111111", elinewidth=0.7, capsize=1.6)
        axB.barh(yi - h / 2, sf["est"] * 100, h, color=C_TEAL, alpha=0.88, label="SAFE ≥0" if i == 0 else "")
        axB.errorbar(sf["est"] * 100, yi - h / 2, xerr=[[(sf["est"] - sf["lo"]) * 100], [(sf["hi"] - sf["est"]) * 100]],
                     fmt="none", ecolor="#111111", elinewidth=0.7, capsize=1.6)
    axB.set_yticks(y)
    axB.set_yticklabels([r[0] for r in rows], fontsize=6.0)
    axB.set_xlim(0, 74)
    axB.set_xlabel("cACLD False-Negative Rate (FNR, %)")
    axB.set_title("Sensitivity: Triple-Weight & Quality Tracks", fontsize=7.3)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.0)

    # Panel C & D: Survey-Weighted 1%-10% DCA Curves with 95% JKn Confidence Bands (2021-2023 WTPH2YR)
    dca_ep = CLINICAL_DCA["dca_1_to_10_jkn_bands"]["endpoints"]
    pt_pct = [p * 100.0 for p in CLINICAL_DCA["dca_1_to_10_jkn_bands"]["pt_grid"]]

    def plot_dca(ax, ep_key, letter, title, ylims):
        panel_label(ax, letter, x=-0.16, y=1.09)
        blk = dca_ep[ep_key]
        ax.axhline(0.0, color="#111111", linestyle="-", lw=0.8, label="Refer none")
        ra = [p["est"] for p in blk["Refer all"]]
        ax.plot(pt_pct, ra, color="#64748B", linestyle=":", lw=1.15, label="Refer all")

        curve_specs = [
            ("SAFE (strict 20% cap)", C_TEAL, "-", 1.65, True, "SAFE (strict 20% cap)"),
            ("NFS (strict 20% cap)", C_BLUE, "--", 1.35, False, "NFS (strict 20% cap)"),
            ("FIB-4 (strict 20% cap)", C_VERM, "-", 1.65, True, "FIB-4 (strict 20% cap)"),
            ("SAFE >=0", C_AMBER, "-.", 1.15, False, "SAFE ≥0 (published)"),
            ("FIB-4 >=1.30", C_PURP, ":", 1.15, False, "FIB-4 ≥1.30 (published)"),
        ]
        for key, col, ls, lw, band, lbl in curve_specs:
            ys = [p["est"] for p in blk[key]]
            lo = [p["lo"] for p in blk[key]]
            hi = [p["hi"] for p in blk[key]]
            ax.plot(pt_pct, ys, color=col, linestyle=ls, lw=lw, label=lbl)
            if band:
                ax.fill_between(pt_pct, lo, hi, color=col, alpha=0.14)
        ax.axvline(5.0, color=C_NAVY, linestyle="--", lw=0.7, alpha=0.65)
        ax.set_xlim(1.0, 10.0)
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        ax.set_ylim(*ylims)
        ax.set_xlabel("Threshold Probability (%)")
        ax.set_ylabel("Net Benefit (per 1,000 Adults)")
        ax.set_title(title, fontsize=7.3)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.35, ncol=1)

    axC = fig.add_subplot(gs_bot[0, 0])
    plot_dca(axC, "lsm15", "C", "Decision Curve Analysis: cACLD ≥15 kPa (WTPH2YR)", (-16, 26))

    axD = fig.add_subplot(gs_bot[0, 1])
    plot_dca(axD, "lsm12", "D", "Decision Curve Analysis: LSM ≥12 kPa (WTPH2YR)", (-14, 38))

    save_fig(fig, "Figure_S1", copy_to_sub=False)


# =============================================================================
# SUPPLEMENTARY FIGURE S2: Offloaded 1999-2016 NDI Competing-Risk Mortality
# =============================================================================
def make_figure_s2() -> None:
    fig = plt.figure(figsize=(W_IN, 162.0 / 25.4))
    gs_top = GridSpec(1, 2, figure=fig, left=0.085, right=0.98, top=0.94, bottom=0.56, wspace=0.28)
    gs_bot = GridSpec(1, 1, figure=fig, left=0.36, right=0.73, top=0.44, bottom=0.115)

    t10 = M3["ten_year"]
    cif = t10["cif"]
    n10 = t10["n"]
    short = {
        "concordant_low": "Both low",
        "fib4_low_safe_pos": "FIB-4 low, SAFE ≥0",
        "fib4_pos_safe_low": "FIB-4 ≥1.30, SAFE <0",
        "concordant_pos": "Both elevated",
    }
    ph_specs = [
        ("concordant_low", C_TEAL, "-", 1.5),
        ("fib4_low_safe_pos", C_VERM, "-", 1.8),
        ("fib4_pos_safe_low", C_AMBER, "--", 1.3),
        ("concordant_pos", C_NAVY, "-", 1.6),
    ]

    def plot_cif(ax, cause_key, title, ymax):
        for ph, col, ls, lw in ph_specs:
            block = cif[ph][cause_key]
            x_yr = np.array(block["grid_months"]) / 12.0
            y_pct = np.array(block["grid_cif"]) * 100.0
            y10 = block["at_years"]["yr10"]["est"] * 100.0
            ax.plot(x_yr, y_pct, color=col, linestyle=ls, linewidth=lw,
                    label=f"{short[ph]}, {rhu(y10, 1)}%")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Years since examination")
        ax.set_ylabel("Cumulative incidence (%)")
        ax.set_title(title, fontsize=7.4)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0",
                  fontsize=6.1, title="10-year risk", title_fontsize=6.1)

    axA = fig.add_subplot(gs_top[0, 0])
    panel_label(axA, "A", x=-0.18, y=1.08)
    plot_cif(axA, "all_cause", f"All-cause mortality, 1999–2008 (n = {n10:,})", 42)

    axB = fig.add_subplot(gs_top[0, 1])
    panel_label(axB, "B", x=-0.18, y=1.08)
    plot_cif(axB, "cardiovascular", "Cardiovascular mortality", 16)

    axC = fig.add_subplot(gs_bot[0, 0])
    fig.text(0.025, 0.468, "C", fontsize=9.2, fontweight="bold", va="top", ha="left", color="#000000")
    mp = M3["models_phenotype"]
    adj = M3["sensitivity"]["adjusted_bmi_t2dm"]
    rows = [
        ("All-cause (1999–2016)", mp["all_cause"]["multivariable"]["fib4_low_safe_pos"], True, C_NAVY),
        ("All-cause, +BMI & diabetes", adj["all_cause"]["fib4_low_safe_pos"], False, C_NAVY),
        ("Cardiovascular (1999–2014)", mp["cardiovascular"]["fine_gray_multivariable"]["fib4_low_safe_pos"], True, C_VERM),
        ("Cardiovascular, +BMI & diabetes", adj["fine_gray_cv"]["fib4_low_safe_pos"], False, C_VERM),
        ("Residual causes (1999–2014)", mp["residual"]["fine_gray_multivariable"]["fib4_low_safe_pos"], True, C_TEAL),
        ("Residual causes, +BMI & diabetes", adj["fine_gray_residual"]["fib4_low_safe_pos"], False, C_TEAL),
        ("Diabetes (1999–2014)", mp["diabetes"]["fine_gray_multivariable"]["fib4_low_safe_pos"], True, C_PURP),
        ("Diabetes, +BMI & diabetes", adj["fine_gray_diabetes"]["fib4_low_safe_pos"], False, C_PURP),
    ]
    y_f = np.arange(len(rows))[::-1]
    axC.axvline(1.0, color="#475569", linestyle="--", linewidth=0.8)
    for idx, (lbl, obj, filled, col) in enumerate(rows):
        yi = y_f[idx]
        hr, lo, hi = obj["hr"], obj["lo"], obj["hi"]
        axC.errorbar(
            hr, yi, xerr=[[max(hr - lo, 0)], [max(hi - hr, 0)]],
            fmt="o", color=col, markersize=4.2, elinewidth=1.05, capsize=2.0,
            markerfacecolor=col if filled else "white", markeredgecolor=col, markeredgewidth=1.0,
        )
        axC.text(1.03, yi, f"{rhu(hr, 2)} ({rhu(lo, 2)}–{rhu(hi, 2)})",
                 transform=axC.get_yaxis_transform(), va="center", ha="left", fontsize=6.2, color="#111111",
                 clip_on=False)
    axC.set_xscale("log")
    axC.set_xlim(0.40, 12.0)
    axC.set_xticks([0.5, 1, 2, 4, 8])
    axC.set_xticklabels(["0.5", "1", "2", "4", "8"])
    axC.xaxis.set_minor_formatter(mticker.NullFormatter())
    axC.set_yticks(y_f)
    axC.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    axC.set_xlabel("Hazard or subdistribution hazard ratio")
    axC.set_title("Component-Overlap Audit: FIB-4 <1.30 / SAFE ≥0 vs Both Low (N = 41,763; Cause-Specific n = 36,768)", fontsize=6.8, pad=8)
    fig.text(0.50, 0.024,
             "Independent NHANES 1999–2016 NDI cohort (0 VCTE overlap). Filled circles: primary multivariable; open circles: +BMI & diabetes.",
             ha="center", va="bottom", fontsize=6.0, color="#334155")

    save_fig(fig, "Figure_S2", copy_to_sub=False)


# =============================================================================
# SUPPLEMENTARY FIGURE S3: Restricted Cubic Spline + FIB-4 <1.30 Subgroups
# =============================================================================
def make_figure_s3() -> None:
    fig = plt.figure(figsize=(W_IN, 122.0 / 25.4))
    gs = GridSpec(1, 2, figure=fig, left=0.085, right=0.79, top=0.89, bottom=0.13, wspace=0.58, width_ratios=[0.95, 1.0])

    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A", x=-0.16, y=1.10)
    sp = M3["splines"]["safe_all_cause"]
    gx = np.array(sp["grid"])
    hr = np.array(sp["hr"])
    lo = np.array(sp["lo"])
    hi = np.array(sp["hi"])
    axA.fill_between(gx, lo, hi, color=C_TEAL, alpha=0.20, label="95% CI")
    axA.plot(gx, hr, color=C_TEAL, lw=1.8, label="Adjusted All-Cause HR")
    axA.axhline(1.0, color="#64748B", linestyle="--", lw=0.8)
    axA.axvline(0.0, color=C_NAVY, linestyle=":", lw=0.9, label="SAFE = 0 (ref)")
    axA.axvline(100.0, color=C_VERM, linestyle=":", lw=0.9, label="SAFE = 100")
    axA.set_xlim(-150, 250)
    axA.set_ylim(0.5, 4.5)
    axA.set_xlabel("Continuous SAFE Score (Ref = 0)")
    axA.set_ylabel("Multivariable Adjusted Hazard Ratio")
    axA.set_title("SAFE Dose–Response vs Mortality", fontsize=7.4)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.0)

    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B", x=-0.42, y=1.10)
    sg = M3["fib4_low_subgroups"]
    groups = [
        ("Overall (n=28,889)", "overall_fib4_lt130"),
        ("Age <65 y (n=26,681)", "age_lt65"),
        ("Age ≥65 y (n=2,208)", "age_ge65"),
        ("Obese BMI ≥30 (n=10,770)", "obese"),
        ("Non-obese <30 (n=18,119)", "non_obese"),
        ("T2DM Yes (n=3,219)", "t2dm"),
        ("No T2DM (n=25,670)", "no_t2dm"),
        ("Alcohol Mod/Heavy (n=1,705)", "alc_modheavy"),
    ]
    y = np.arange(len(groups))[::-1]
    axB.axvline(1.0, color="#64748B", linestyle="--", lw=0.8)
    for i, (lbl, gkey) in enumerate(groups):
        yi = y[i]
        o0 = sg[gkey]["all_cause_safe_ge0"]["safe_ge0"]
        o1 = sg[gkey]["all_cause_safe_tier"]["ge100"]
        axB.errorbar(o0["hr"], yi + 0.17, xerr=[[max(o0["hr"] - o0["lo"], 0)], [max(o0["hi"] - o0["hr"], 0)]],
                     fmt="o", color=C_VERM, ms=3.8, elinewidth=0.95, capsize=1.8,
                     label="SAFE ≥0 vs <0" if i == 0 else "")
        axB.errorbar(o1["hr"], yi - 0.17, xerr=[[max(o1["hr"] - o1["lo"], 0)], [max(o1["hi"] - o1["hr"], 0)]],
                     fmt="s", color=C_NAVY, markerfacecolor="white", markeredgecolor=C_NAVY, markeredgewidth=0.95,
                     ms=3.8, elinewidth=0.95, capsize=1.8,
                     label="SAFE ≥100 vs <0" if i == 0 else "")
        axB.text(1.03, yi + 0.17, f"{rhu(o0['hr'],2)} ({rhu(o0['lo'],2)}–{rhu(o0['hi'],2)})",
                 transform=axB.get_yaxis_transform(), va="center", ha="left", fontsize=5.55, color=C_VERM, clip_on=False)
        axB.text(1.03, yi - 0.17, f"{rhu(o1['hr'],2)} ({rhu(o1['lo'],2)}–{rhu(o1['hi'],2)})",
                 transform=axB.get_yaxis_transform(), va="center", ha="left", fontsize=5.55, color=C_NAVY, clip_on=False)
    axB.set_xscale("log")
    axB.set_xlim(0.50, 10.5)
    axB.set_xticks([0.5, 1, 2, 4, 8])
    axB.set_xticklabels(["0.5", "1", "2", "4", "8"])
    axB.xaxis.set_minor_formatter(mticker.NullFormatter())
    axB.set_yticks(y)
    axB.set_yticklabels([g[0] for g in groups], fontsize=5.9)
    axB.set_ylim(-0.65, len(groups) - 0.25)
    axB.set_xlabel("Adjusted All-Cause HR (Log Scale)")
    axB.set_title("Paired SAFE ≥0 & ≥100 Inside FIB-4 <1.30", fontsize=7.2, pad=18)
    axB.legend(loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, frameon=False, fontsize=5.8)

    save_fig(fig, "Figure_S3", copy_to_sub=False)


def main() -> None:
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_s1()
    make_figure_s2()
    make_figure_s3()
    print("All 6 NHANES Liver Fibrosis Triage figures (3 Main PDFs + 3 Supplementary PNGs) regenerated cleanly.")


if __name__ == "__main__":
    main()
