#!/usr/bin/env python3
"""Stage 3a — Generate 5 publication-grade 170 mm vector PDFs and 300-DPI PNG previews
from frozen _WORK/03_results/master_results.json.
"""
from __future__ import annotations

import json
import shutil
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK/03_results/master_results.json"
FIG_DIR = ROOT / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG = ROOT / "figures/pdf"
APT_FIG = ROOT / "figures/reach_pdf"
for d in (FIG_DIR, PREV_DIR, SUB_FIG, APT_FIG):
    d.mkdir(parents=True, exist_ok=True)

M = json.loads(RES.read_text(encoding="utf-8"))
M12 = M["module12_vcte_diagnostic_and_drift"]
M3 = M["module3_competing_risk_mortality"]
M4 = M["module4_who_and_histopathology"]

W_IN = 170.0 / 25.4  # Exact 170.0 mm

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.grid": False,
    "font.size": 6.8,
    "axes.titlesize": 7.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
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
        shutil.copy2(pdf_p, APT_FIG / f"{stem}.pdf")
    print(f"Saved {pdf_p.name} + preview PNG")


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.08) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="top", ha="left", color="#111111")


# =============================================================================
# FIGURE 1: Four-Arm Study Design + Post-Pandemic VCTE Fibrosis Surge
# =============================================================================
def make_figure_1() -> None:
    fig = plt.figure(figsize=(W_IN, 134.0 / 25.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.98, 1.15],
                  left=0.075, right=0.975, top=0.955, bottom=0.085, hspace=0.36, wspace=0.28)

    # Panel A: Non-overlapping 4-Arm Architecture Flowchart
    axA = fig.add_subplot(gs[0, :])
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 44)
    axA.axis("off")
    axA.text(-0.055, 1.05, "A", transform=axA.transAxes, fontsize=9.5, fontweight="bold", va="top")
    axA.text(0.0, 1.04, "Four-Arm Strictly Non-Overlapping Study Architecture & Dual-Weight Framework",
             transform=axA.transAxes, fontsize=7.6, fontweight="bold", va="top", color=C_NAVY)

    boxes = [
        (0.5, 16.0, 23.2, 23.5, C_BLUE, "#EEF5FA",
         "Arm 1A: Pre-Pandemic\nNHANES 2017–Mar 2020",
         "• 9,023 complete VCTE\n• 6,826 adults (≥20 y)\n• MEC exam weights\n• Fasting: n=3,328\n• cACLD events: 144"),
        (25.7, 16.0, 23.2, 23.5, C_VERM, "#FDF2EC",
         "Arm 1B: Post-Pandemic\nNHANES Aug 2021–Aug 2023",
         "• 6,280 complete VCTE\n• 4,714 adults (≥20 y)\n• Phlebotomy & MEC weights\n• Fasting: n=2,471\n• cACLD events: 136"),
        (50.9, 16.0, 23.4, 23.5, C_TEAL, "#ECF7F3",
         "Arm 2: Linked Mortality\nNHANES 1999–2016",
         "• 53,255 NDI-eligible\n• 41,763 complete NITs\n• 6,997 deaths\n• Causes: 1999–2014\n• 10-year risk: 1999–2008"),
        (76.3, 16.0, 23.2, 23.5, C_PURP, "#F8EEF6",
         "Arm 3: External Anchor\nWHO & HCC Histology",
         f"• WHO ICD-10: {M4['who']['n_countries_any_2000plus_both_causes']} nations\n"
         f"• {M4['who']['n_countries_paired_early_and_late']} paired early/late\n"
         "• USA annual K70/K74\n• INSERM (n=243)\n• TCGA-LIHC (n=218)"),
    ]
    for x, y, w, h, ec, fc, title, body in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                                       facecolor=fc, edgecolor=ec, linewidth=1.0)
        axA.add_patch(rect)
        hdr = mpatches.FancyBboxPatch((x, y + h - 6.8), w, 6.8, boxstyle="round,pad=0.35,rounding_size=1.0",
                                      facecolor=ec, edgecolor=ec, linewidth=0.5)
        axA.add_patch(hdr)
        axA.text(x + w / 2, y + h - 3.4, title, ha="center", va="center", fontsize=6.5, fontweight="bold", color="white")
        axA.text(x + 1.0, y + h - 8.2, body, ha="left", va="top", fontsize=6.5, color="#1F2933", linespacing=1.36)

    bot = mpatches.FancyBboxPatch((0.5, 1.2), 99.0, 10.6, boxstyle="round,pad=0.35,rounding_size=1.0",
                                  facecolor="#F5F7FA", edgecolor=C_NAVY, linewidth=0.9)
    axA.add_patch(bot)
    axA.text(50.0, 6.5,
             "(1) Diagnostic Accuracy Across Liver Disease Groups (Pooled VCTE N = 11,540)\n"
             "(2) Temporal Calibration  •  (3) Prespecified Referral Targets  •  (4) Competing Mortality & WHO/Histology",
             ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_NAVY, linespacing=1.45)
    for cx in (12.1, 37.3, 62.6, 87.9):
        axA.annotate("", xy=(cx, 12.2), xytext=(cx, 15.6),
                     arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=0.9, mutation_scale=8))

    # Panel B: Pre vs Post-Pandemic VCTE LSM Prevalence
    axB = fig.add_subplot(gs[1, 0])
    panel_label(axB, "B", x=-0.15, y=1.08)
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

    axB.bar(x - w / 2, pre_v, w, color=C_BLUE, alpha=0.9, label="2017–2020 Pre-Pandemic", edgecolor="white", linewidth=0.5)
    axB.errorbar(x - w / 2, pre_v, yerr=[pre_lo, pre_hi], fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0)
    axB.bar(x + w / 2, post_v, w, color=C_VERM, alpha=0.9, label="2021–2023 Post-Pandemic", edgecolor="white", linewidth=0.5)
    axB.errorbar(x + w / 2, post_v, yerr=[post_lo, post_hi], fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0)

    for i, c in enumerate(cats):
        rel = dr[c]["relative_change"] * 100
        pv = dr[c]["difference"]["p"]
        pstr = f"P={pv:.3f}" if pv >= 0.001 else "P<0.001"
        top_y = max(pre_v[i] + pre_hi[i], post_v[i] + post_hi[i]) + 0.5
        axB.text(x[i], top_y, f"+{rhu(rel, 0)}%\n({pstr})", ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                 color=C_VERM if pv < 0.05 else C_SLATE)

    axB.set_xticks(x)
    axB.set_xticklabels(lbls, fontsize=6.5)
    axB.set_ylabel("Survey-Weighted Prevalence (%)")
    axB.set_ylim(0, 16.5)
    axB.set_title("National VCTE Fibrosis Surge (Adults ≥20 y)", fontsize=7.6, pad=6)
    axB.legend(frameon=False, loc="upper right", fontsize=6.5)
    axB.text(0.98, 0.72, "Steatosis (CAP ≥274 dB/m):\n43.0% → 40.6% (P=0.079)", transform=axB.transAxes,
             ha="right", va="top", fontsize=6.5, color=C_SLATE,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))

    # Panel C: cACLD Prevalence Across Delphi Etiologies
    axC = fig.add_subplot(gs[1, 1])
    panel_label(axC, "C", x=-0.15, y=1.08)
    ets = ["ALD", "Viral hepatitis", "MASLD", "MetALD", "No SLD"]
    et_lbls = ["ALD", "Viral\n(HBV/HCV)", "MASLD", "MetALD", "No SLD"]
    eb = M12["prevalence_by_etiology_cycle"]
    x2 = np.arange(len(ets))
    epre = [eb[e]["2017-2020"]["lsm15"]["est"] * 100 for e in ets]
    epost = [eb[e]["2021-2023"]["lsm15"]["est"] * 100 for e in ets]
    epre_hi = [(eb[e]["2017-2020"]["lsm15"]["hi"] - eb[e]["2017-2020"]["lsm15"]["est"]) * 100 for e in ets]
    epre_lo = [(eb[e]["2017-2020"]["lsm15"]["est"] - eb[e]["2017-2020"]["lsm15"]["lo"]) * 100 for e in ets]
    epost_hi = [(eb[e]["2021-2023"]["lsm15"]["hi"] - eb[e]["2021-2023"]["lsm15"]["est"]) * 100 for e in ets]
    epost_lo = [(eb[e]["2021-2023"]["lsm15"]["est"] - eb[e]["2021-2023"]["lsm15"]["lo"]) * 100 for e in ets]

    axC.bar(x2 - w / 2, epre, w, color=C_BLUE, alpha=0.9, edgecolor="white", linewidth=0.5)
    axC.errorbar(x2 - w / 2, epre, yerr=[epre_lo, epre_hi], fmt="none", ecolor="#111111", elinewidth=0.7, capsize=1.8)
    axC.bar(x2 + w / 2, epost, w, color=C_VERM, alpha=0.9, edgecolor="white", linewidth=0.5)
    axC.errorbar(x2 + w / 2, epost, yerr=[epost_lo, epost_hi], fmt="none", ecolor="#111111", elinewidth=0.7, capsize=1.8)

    for i in range(len(ets)):
        axC.text(x2[i] - w / 2 - 0.05, epre[i] + epre_hi[i] + 0.7, f"{rhu(epre[i], 1)}", ha="center", va="bottom", fontsize=6.5, color=C_BLUE)
        axC.text(x2[i] + w / 2 + 0.05, epost[i] + epost_hi[i] + 0.7, f"{rhu(epost[i], 1)}", ha="center", va="bottom", fontsize=6.5, color=C_VERM, fontweight="bold")

    axC.set_xticks(x2)
    axC.set_xticklabels(et_lbls, fontsize=6.5)
    axC.set_ylabel("cACLD (LSM ≥15 kPa) Prevalence (%)")
    axC.set_ylim(0, 46.0)
    axC.set_title("cACLD Prevalence by Liver Disease Group", fontsize=7.6, pad=6)
    aor15 = M12["drift_standardized"]["lsm15"]["adjusted_or_post_vs_pre"]
    axC.text(0.98, 0.96,
             f"Overall, Post vs Pre:\n"
             f"aOR = {rhu(aor15['est'], 2)} ({rhu(aor15['lo'], 2)}–{rhu(aor15['hi'], 2)})\n"
             f"P = {aor15['p']:.4f}",
             transform=axC.transAxes, ha="right", va="top", fontsize=6.5, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF5FA", edgecolor=C_BLUE, lw=0.7))

    save_fig(fig, "Figure_1", copy_to_sub=True)


# =============================================================================
# FIGURE 2: AUROC, Temporal Calibration Drift, DCA, and FNR-Referral Frontier
# =============================================================================
def make_figure_2() -> None:
    fig = plt.figure(figsize=(W_IN, 140.0 / 25.4))
    gs = GridSpec(2, 2, figure=fig, left=0.085, right=0.97, top=0.945, bottom=0.08, hspace=0.35, wspace=0.28)

    # Panel A: Weighted ROC Curves
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A", x=-0.16, y=1.08)
    rc = M12["roc_curves"]["pooled"]["lsm15"]
    au = M12["auroc"]["pooled"]["lsm15"]
    styles = [("SAFE", C_TEAL, "-", 1.7), ("NFS", C_BLUE, "--", 1.3), ("APRI", C_AMBER, "-.", 1.3), ("FIB-4", C_VERM, "-", 1.7)]
    for nm, col, ls, lw in styles:
        axA.plot(rc[nm]["fpr"], rc[nm]["tpr"], color=col, linestyle=ls, linewidth=lw,
                 label=f"{nm}: {rhu(au[nm]['est'], 3)} ({rhu(au[nm]['lo'], 3)}–{rhu(au[nm]['hi'], 3)})")
    axA.plot([0, 1], [0, 1], ":", color="#94A3B8", linewidth=0.8)
    axA.set_xlabel("1 − Specificity (False-Positive Rate)")
    axA.set_ylabel("Sensitivity (True-Positive Rate)")
    axA.set_title("Discrimination for cACLD (LSM ≥15 kPa)", fontsize=7.5)
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)
    diff_sf = au["SAFE minus FIB-4"]
    p_sf = diff_sf["p"]
    p_txt = "P < 0.001" if p_sf < 0.001 else f"P = {p_sf:.3f}"
    axA.text(0.03, 0.96, f"SAFE vs FIB-4:\nΔAUROC = +{rhu(diff_sf['est'], 3)}\n{p_txt}",
             transform=axA.transAxes, va="top", ha="left", fontsize=6.5, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECF7F3", edgecolor=C_TEAL, lw=0.6))

    # Panel B: Temporal External Calibration Drift
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B", x=-0.16, y=1.08)
    cal = M12["calibration_temporal"]["lsm15"]
    axB.plot([0, 22], [0, 22], "--", color="#64748B", linewidth=0.9, label="Ideal calibration")
    styles_cal = [("SAFE", C_TEAL, "o"), ("FIB-4", C_VERM, "s"),
                  ("NFS", C_BLUE, "^"), ("APRI", C_AMBER, "D")]
    assert {row[0] for row in styles_cal} == set(cal)
    for nm, col, mk in styles_cal:
        decs = cal[nm]["deciles"]
        px = [d["pred"] * 100 for d in decs]
        oy = [d["obs"] * 100 for d in decs]
        citl = cal[nm]["citl_intercept"]["est"]
        oe = cal[nm]["observed_expected_ratio"]["est"]
        axB.plot(px, oy, color=col, marker=mk, markersize=3.2, linewidth=1.1,
                 linestyle="--" if nm == "APRI" else "-",
                 label=f"{nm} (CITL +{rhu(citl, 2)}, O:E {rhu(oe, 2)})")
    axB.set_xlim(0, 16)
    axB.set_ylim(0, 24)
    axB.set_xlabel("Predicted cACLD Risk from 2017–2020 (%)")
    axB.set_ylabel("Observed 2021–2023 cACLD Risk (%)")
    axB.set_title("Temporal Calibration Drift (2017–20 → 2021–23)", fontsize=7.4)
    axB.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)
    oe_vals = [cal[nm]["observed_expected_ratio"] for nm, _, _ in styles_cal]
    oe_lo = min(v["est"] for v in oe_vals)
    oe_hi = max(v["est"] for v in oe_vals)
    n_excl = sum(1 for v in oe_vals if v["lo"] > 1 or v["hi"] < 1)
    axB.text(0.97, 0.04,
             f"O:E {rhu(oe_lo, 2)}–{rhu(oe_hi, 2)}\n"
             f"{n_excl} of {len(oe_vals)} joint 95% CIs\nexcludes 1",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=6.5, color=C_NAVY, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#94A3B8", lw=0.6))

    # Panel C: Decision Curve Analysis
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C", x=-0.16, y=1.08)
    dc = M12["dca"]["2021-2023"]["lsm15"]
    pts = np.array(dc["pt_grid"]) * 100
    mask = pts <= 10.0
    dca_styles = [
        ("SAFE >=0", "SAFE ≥0", C_TEAL, "-", 1.7),
        ("SAFE >=100", "SAFE ≥100", C_PURP, "-", 1.6),
        ("FIB-4 plus SAFE rescue", "FIB-4 age-adj + SAFE ≥100", C_NAVY, "--", 1.5),
        ("Diabetes-modified two-tier", "Diabetes-modified two-tier", C_BLUE, "-.", 1.25),
        ("FIB-4 >=1.30", "FIB-4 ≥1.30", C_VERM, "-", 1.4),
        ("FIB-4 age-adjusted", "FIB-4 age-adjusted", C_AMBER, "-.", 1.2),
        ("Refer all", "Refer all", "#94A3B8", ":", 1.0),
    ]
    for k, lbl, col, ls, lw in dca_styles:
        vals = np.array(dc["curves"][k]) * 1000
        axC.plot(pts[mask], vals[mask], color=col, linestyle=ls, linewidth=lw, label=lbl)
    axC.axhline(0, color="#334155", linewidth=0.8)
    axC.axvline(2.0, color="#CBD5E1", linestyle="--", linewidth=0.7)
    axC.axvline(5.0, color="#CBD5E1", linestyle="--", linewidth=0.7)
    axC.set_xlim(1.0, 10.0)
    axC.set_ylim(-6.0, 26.0)
    axC.set_xlabel("Threshold Probability for VCTE Referral (%)")
    axC.set_ylabel("Net Benefit (per 1,000 Adults)")
    axC.set_title("Decision Curve Analysis (Post-Pandemic cACLD)", fontsize=7.5)
    axC.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5, labelspacing=0.30)
    axC.text(2.15, -4.8, "pt=2%", fontsize=6.5, color="#475569")
    axC.text(5.15, -4.8, "pt=5%", fontsize=6.5, color="#475569")

    # Panel D: FNR vs Referral Trade-Off Frontier with explicit non-overlapping callout positions
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D", x=-0.16, y=1.08)
    dg = M12["diagnostic"]["pooled"]["lsm15"]
    # (key, label, color, marker, xytext_data_coords, ha, bold)
    pts_d = [
        ("APRI >=0.5", "APRI ≥0.5", C_SLATE, "X", (12.0, 81.0), "left", False),
        ("FIB-4 age-adjusted", "FIB-4 age-adj", C_AMBER, "P", (24.0, 70.0), "left", False),
        ("FIB-4 >=1.30", "FIB-4 ≥1.30", C_VERM, "o", (34.0, 56.5), "left", True),
        ("Diabetes-modified two-tier", "Diabetes-mod", C_BLUE, "^", (36.5, 42.0), "left", False),
        ("SAFE >=100", "SAFE ≥100", "#2A9D8F", "v", (1.2, 31.5), "left", False),
        ("FIB-4 plus SAFE rescue", "FIB-4 + SAFE ≥100", C_NAVY, "s", (12.5, 10.0), "left", True),
        ("SAFE >=0", "SAFE ≥0", C_TEAL, "o", (34.0, 25.5), "left", True),
        ("NFS >=-1.455", "NFS ≥−1.455", C_PURP, "D", (32.0, 3.0), "left", False),
    ]
    for k, lbl, col, mk, (tx, ty), ha, bold in pts_d:
        ref = dg[k]["referral_rate"]["est"] * 100
        fnr = dg[k]["fnr"]["est"] * 100
        fnr_lo = (dg[k]["fnr"]["est"] - dg[k]["fnr"]["lo"]) * 100
        fnr_hi = (dg[k]["fnr"]["hi"] - dg[k]["fnr"]["est"]) * 100
        axD.errorbar(ref, fnr, yerr=[[fnr_lo], [fnr_hi]], fmt=mk, color=col, markersize=5.0, elinewidth=0.8, capsize=1.8, zorder=4)
        sep_ch = "\n" if k in ("SAFE >=100", "FIB-4 plus SAFE rescue") else " "
        axD.annotate(f"{lbl}{sep_ch}({rhu(ref,1)}%, {rhu(fnr,1)}%)", xy=(ref, fnr), xytext=(tx, ty),
                     ha=ha, va="center", fontsize=6.5, color=col, fontweight="bold" if bold else "normal",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.75, shrinkA=1, shrinkB=3))
    axD.set_xlim(0, 68)
    axD.set_ylim(-3, 90)
    axD.set_xlabel("Adults Referred to VCTE (% of US Adults)")
    axD.set_ylabel("Missed cACLD Cases — FNR (%)")
    axD.set_title("Missed cACLD vs VCTE Workload (Pooled)", fontsize=7.5)

    save_fig(fig, "Figure_2", copy_to_sub=True)


# =============================================================================
# FIGURE 3: Health-Equity Audit (FNR Heatmap + Over-Referral & EOD Panel)
# =============================================================================
def make_figure_3() -> None:
    fig = plt.figure(figsize=(W_IN, 138.0 / 25.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.34, 1.0], left=0.165, right=0.965, top=0.89, bottom=0.11, wspace=0.36)

    eq = M12["equity"]["lsm15"]
    strats = ["FIB-4 >=1.30", "FIB-4 age-adjusted", "Diabetes-modified two-tier", "FIB-4 plus SAFE rescue", "SAFE >=0"]
    strat_lbls = ["FIB-4\n≥1.30", "FIB-4\nage-adj", "Diabetes-\nmod", "FIB-4 +\nSAFE ≥100", "SAFE\n≥0"]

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
    axA.set_xticklabels(strat_lbls, fontsize=6.5, fontweight="bold")
    axA.xaxis.tick_top()
    axA.set_yticks(np.arange(len(rows_spec)))
    axA.set_yticklabels([r[2] for r in rows_spec], fontsize=6.5)

    for sep in (4.5, 7.5, 9.5, 13.5, 17.5):
        axA.axhline(sep, color="white", linewidth=1.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if v >= 64 else "#111111"
            axA.text(j, i, f"{rhu(v, 1)}", ha="center", va="center", fontsize=6.5, color=tc,
                     fontweight="bold" if v >= 45 else "normal")
    axA.set_title("cACLD False-Negative Rate (% Missed)", fontsize=7.6, pad=24)
    cbar = fig.colorbar(im, ax=axA, orientation="horizontal", fraction=0.032, pad=0.035)
    cbar.set_label("FNR (% Missed; *<30 unweighted cACLD cases)", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.5)

    # Panel B: Over-Referral Among LSM <8 kPa
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B", x=-0.26, y=1.10)
    ov_rows = [
        ("Age ≥65 y", eq["FIB-4 >=1.30"]["Age"][">=65"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["Age"][">=65"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["Age"][">=65"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["Age"][">=65"]["over_referral_lsm_lt8"]["est"] * 100),
        ("Age 35–64 y", eq["FIB-4 >=1.30"]["Age"]["35-64"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["Age"]["35-64"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["Age"]["35-64"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["Age"]["35-64"]["over_referral_lsm_lt8"]["est"] * 100),
        ("T2DM Yes", eq["FIB-4 >=1.30"]["Type 2 diabetes"]["Yes"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["Type 2 diabetes"]["Yes"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["Type 2 diabetes"]["Yes"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["Type 2 diabetes"]["Yes"]["over_referral_lsm_lt8"]["est"] * 100),
        ("BMI ≥35", eq["FIB-4 >=1.30"]["BMI"][">=35"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["BMI"][">=35"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["BMI"][">=35"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["BMI"][">=35"]["over_referral_lsm_lt8"]["est"] * 100),
        ("MASLD", eq["FIB-4 >=1.30"]["Etiology"]["MASLD"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["Etiology"]["MASLD"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["Etiology"]["MASLD"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["Etiology"]["MASLD"]["over_referral_lsm_lt8"]["est"] * 100),
        ("Viral", eq["FIB-4 >=1.30"]["Etiology"]["Viral hepatitis"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["Etiology"]["Viral hepatitis"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["Etiology"]["Viral hepatitis"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["Etiology"]["Viral hepatitis"]["over_referral_lsm_lt8"]["est"] * 100),
        ("NH Black", eq["FIB-4 >=1.30"]["Race/ethnicity"]["Non-Hispanic Black"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["Race/ethnicity"]["Non-Hispanic Black"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["Race/ethnicity"]["Non-Hispanic Black"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["Race/ethnicity"]["Non-Hispanic Black"]["over_referral_lsm_lt8"]["est"] * 100),
        ("NH Asian", eq["FIB-4 >=1.30"]["Race/ethnicity"]["Non-Hispanic Asian"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 age-adjusted"]["Race/ethnicity"]["Non-Hispanic Asian"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["FIB-4 plus SAFE rescue"]["Race/ethnicity"]["Non-Hispanic Asian"]["over_referral_lsm_lt8"]["est"] * 100,
         eq["SAFE >=0"]["Race/ethnicity"]["Non-Hispanic Asian"]["over_referral_lsm_lt8"]["est"] * 100),
    ]
    y = np.arange(len(ov_rows))[::-1]
    for idx, (lbl, f1, fa, fs, sf) in enumerate(ov_rows):
        yi = y[idx]
        # Neighbouring or identical estimates must stay distinguishable.
        for offset, x, color, marker, label in [
            (0.27, f1, C_VERM, "o", "FIB-4 ≥1.30"),
            (0.09, fa, C_AMBER, "^", "FIB-4 age-adj"),
            (-0.09, fs, C_NAVY, "s", "FIB-4 + SAFE ≥100"),
            (-0.27, sf, C_TEAL, "D", "SAFE ≥0"),
        ]:
            axB.scatter(x, yi + offset, color=color, s=18, marker=marker, linewidths=0,
                        zorder=3, label=label if idx == 0 else "")
    axB.set_yticks(y)
    axB.set_yticklabels([r[0] for r in ov_rows], fontsize=6.5)
    axB.set_xlim(0, 96)
    axB.set_ylim(-2.9, len(ov_rows) - 0.3)
    axB.set_xlabel("Over-Referral in LSM <8 kPa (%)")
    axB.set_title("Over-Referral & Equity Gaps", fontsize=7.6, pad=24)
    axB.legend(loc="lower center", bbox_to_anchor=(0.48, 0.995), ncol=2, frameon=False, fontsize=6.5, columnspacing=0.8, handletextpad=0.3)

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
             transform=axB.transAxes, ha="center", va="bottom", fontsize=6.5, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF5FA", edgecolor=C_BLUE, lw=0.7))

    save_fig(fig, "Figure_3", copy_to_sub=True)


# =============================================================================
# FIGURE 4: Ten-year risk and metabolic attenuation of discordant mortality
# =============================================================================
def make_figure_4() -> None:
    fig = plt.figure(figsize=(W_IN, 158.0 / 25.4))
    gs_top = GridSpec(1, 2, figure=fig, left=0.08, right=0.98, top=0.94, bottom=0.55, wspace=0.28)
    gs_bot = GridSpec(1, 1, figure=fig, left=0.40, right=0.70, top=0.44, bottom=0.12)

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
                  fontsize=6.5, title="10-year risk", title_fontsize=6.5)

    axA = fig.add_subplot(gs_top[0, 0])
    panel_label(axA, "A", x=-0.18, y=1.08)
    plot_cif(axA, "all_cause", f"All-cause mortality, 1999–2008 (n = {n10:,})", 42)

    axB = fig.add_subplot(gs_top[0, 1])
    panel_label(axB, "B", x=-0.18, y=1.08)
    plot_cif(axB, "cardiovascular", "Cardiovascular mortality", 16)

    axC = fig.add_subplot(gs_bot[0, 0])
    panel_label(axC, "C", x=-0.08, y=1.08)
    mp = M3["models_phenotype"]
    adj = M3["sensitivity"]["adjusted_bmi_t2dm"]
    rows = [
        ("All-cause", mp["all_cause"]["multivariable"]["fib4_low_safe_pos"], True, C_NAVY),
        ("All-cause, +BMI and diabetes", adj["all_cause"]["fib4_low_safe_pos"], False, C_NAVY),
        ("Cardiovascular", mp["cardiovascular"]["fine_gray_multivariable"]["fib4_low_safe_pos"], True, C_VERM),
        ("Cardiovascular, +BMI and diabetes", adj["fine_gray_cv"]["fib4_low_safe_pos"], False, C_VERM),
        ("Residual causes", mp["residual"]["fine_gray_multivariable"]["fib4_low_safe_pos"], True, C_TEAL),
        ("Residual causes, +BMI and diabetes", adj["fine_gray_residual"]["fib4_low_safe_pos"], False, C_TEAL),
        ("Diabetes", mp["diabetes"]["fine_gray_multivariable"]["fib4_low_safe_pos"], True, C_PURP),
        ("Diabetes, +BMI and diabetes", adj["fine_gray_diabetes"]["fib4_low_safe_pos"], False, C_PURP),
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
        axC.text(1.02, yi, f"{rhu(hr, 2)} ({rhu(lo, 2)}–{rhu(hi, 2)})",
                 transform=axC.get_yaxis_transform(), va="center", ha="left", fontsize=6.5, color="#1F2933",
                 clip_on=False)
    axC.set_xscale("log")
    axC.set_xlim(0.40, 12.0)
    axC.set_xticks([0.5, 1, 2, 4, 8])
    axC.set_xticklabels(["0.5", "1", "2", "4", "8"])
    axC.xaxis.set_minor_formatter(mticker.NullFormatter())
    axC.set_yticks(y_f)
    axC.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    axC.set_xlabel("Hazard or subdistribution hazard ratio")
    axC.set_title("FIB-4 <1.30 and SAFE ≥0 versus both low", fontsize=7.4)
    fig.text(0.40, 0.032,
             "Open symbols add body mass index and diabetes. Cause-specific models use 1999–2014.",
             ha="left", va="bottom", fontsize=6.5, color="#334155")

    save_fig(fig, "Figure_4", copy_to_sub=True)


# =============================================================================
# FIGURE 5: Cross-National WHO Mortality (126 Nations) & HCC Histology (N=461)
# =============================================================================
def make_figure_5() -> None:
    fig = plt.figure(figsize=(W_IN, 146.0 / 25.4))
    gs_top = GridSpec(1, 2, figure=fig, left=0.085, right=0.975, top=0.945, bottom=0.565, wspace=0.28)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.085, right=0.975, top=0.465, bottom=0.145, wspace=0.34)

    who = M4["who"]
    ish = M4["ishak"]

    # Panel A: USA 2000-2023 Annual WHO Mortality ASDR
    axA = fig.add_subplot(gs_top[0, 0])
    panel_label(axA, "A", x=-0.16, y=1.08)
    us = who["usa"]["series"]
    yrs = [r["year"] for r in us]
    axA.axvspan(2019.5, 2023.5, color="#FDE8DC", alpha=0.65, label="Pandemic (2020–2023)")
    axA.plot(yrs, [r["cirrhosis_asdr"] for r in us], color=C_VERM, marker="o", markersize=2.5, lw=1.6, label="CLD/Cirrhosis (K70/K74)")
    axA.plot(yrs, [r["ald_cirrhosis_asdr"] for r in us], color=C_AMBER, marker="s", markersize=2.2, lw=1.3, label="Alcoholic Liver Dis. (K70)")
    axA.plot(yrs, [r["liver_cancer_asdr"] for r in us], color=C_NAVY, marker="^", markersize=2.2, lw=1.4, label="Liver Cancer (C22)")
    axA.plot(yrs, [r["hcc_c220_asdr"] for r in us], color=C_TEAL, linestyle="--", lw=1.2, label="Coded HCC (C22.0)")
    axA.set_xlim(1999.5, 2023.8)
    axA.set_ylim(0, 15.2)
    axA.set_xlabel("Calendar Year")
    axA.set_ylabel("WHO ASDR (per 100,000)")
    axA.set_title("US Chronic Liver & Cancer Mortality", fontsize=7.5)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)
    axA.annotate("+23% K70/K74\n(+31% K70 ALD)", xy=(2021, 11.7), xytext=(2014.3, 12.6),
                 fontsize=6.5, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.8))

    # Panel B: 116 Nations Late-Window Cirrhosis vs Liver Cancer ASDR
    axB = fig.add_subplot(gs_top[0, 1])
    panel_label(axB, "B", x=-0.16, y=1.08)
    all_l = who["all_late_countries"]
    cx = np.array([r["cirrhosis_late"] for r in all_l])
    ly = np.array([r["liver_cancer_late"] for r in all_l])
    axB.scatter(cx, ly, s=16, color=C_BLUE, alpha=0.55, edgecolors="white", linewidths=0.4)
    hl = {
        "United States of America": ("USA", C_VERM, (19.0, 2.0)),
        "France": ("France", C_NAVY, (14.4, 11.6)),
        "Japan": ("Japan", C_TEAL, (0.3, 15.2)),
        "Republic of Korea": ("S. Korea", C_PURP, (10.3, 18.8)),
        "Mexico": ("Mexico", C_AMBER, (32.0, 6.6)),
        "United Kingdom": ("UK", C_SLATE, (15.8, 1.0)),
    }
    for r in all_l:
        if r["name"] in hl:
            short, col, (tx, ty) = hl[r["name"]]
            axB.scatter(r["cirrhosis_late"], r["liver_cancer_late"], s=32, color=col, edgecolors="#111111", linewidths=0.6, zorder=5)
            axB.annotate(short, xy=(r["cirrhosis_late"], r["liver_cancer_late"]), xytext=(tx, ty),
                         fontsize=6.5, fontweight="bold", color=col,
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1, shrinkB=2))
    sp_all = who["all_late_countries_spearman"]
    axB.text(0.98, 0.96, f"n = {sp_all['n']} WHO nations (≥2015)\nSpearman ρ = {rhu(sp_all['rho'], 3)}\nP < 0.001",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.5, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF5FA", edgecolor=C_BLUE, lw=0.6))
    # Keep all national observations on the plot, including the upper tail.
    axB.set_xlim(-1.25, 58)
    axB.set_yscale("log")
    axB.set_ylim(0.4, 93)
    axB.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    axB.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    axB.yaxis.set_minor_locator(mticker.NullLocator())
    assert len(cx) == sp_all["n"] == 116 and np.all((cx >= 0) & (cx < 58) & (ly > 0.4) & (ly < 93))
    axB.set_xlabel("CLD/Cirrhosis ASDR (K70/K74, /100,000)")
    axB.set_ylabel("Liver Cancer ASDR (C22, /100,000, log scale)")
    axB.set_title("Cross-National CLD–Liver Cancer Link", fontsize=7.5)

    # Panel C: 86 Paired Nations % Change Quadrant
    axC = fig.add_subplot(gs_bot[0, 0])
    panel_label(axC, "C", x=-0.16, y=1.08)
    pc = who["paired_countries"]
    dc = np.array([r["cirrhosis_pct_change"] for r in pc])
    dl = np.array([r["liver_cancer_pct_change"] for r in pc])
    axC.axhline(0, color="#64748B", linestyle="--", lw=0.8)
    axC.axvline(0, color="#64748B", linestyle="--", lw=0.8)
    cols_q = [C_VERM if (a > 0 and b > 0) else (C_AMBER if (a <= 0 and b > 0) else (C_BLUE if (a > 0 and b <= 0) else C_TEAL))
              for a, b in zip(dc, dl)]
    axC.scatter(dc, dl, s=16, c=cols_q, alpha=0.72, edgecolors="white", linewidths=0.3)
    hl_c = {
        "United States of America": ("USA", (115, 42)),
        "France": ("France", (-93, 75)),
        "Mexico": ("Mexico", (-44, -80)),
        "United Kingdom": ("UK", (-15, 135)),
        "Japan": ("Japan", (6, -72)),
    }
    for r in pc:
        if r["name"] in hl_c:
            lbl, (tx, ty) = hl_c[r["name"]]
            px, py = r["cirrhosis_pct_change"], r["liver_cancer_pct_change"]
            axC.scatter(px, py, s=30, color="#111111", zorder=5)
            axC.annotate(lbl, xy=(px, py), xytext=(tx, ty), fontsize=6.5, fontweight="bold", color="#111111",
                         arrowprops=dict(arrowstyle="-", color="#334155", lw=0.65, shrinkA=1, shrinkB=2))
    ps = who["paired_summary"]
    n_paired = who["n_countries_paired_early_and_late"]
    axC.text(0.98, 0.23,
             f"{n_paired} paired nations:\nK70/K74 median {rhu(ps['cirrhosis_pct_change_median'],1)}%\n"
             f"Liver cancer rose: {ps['liver_cancer_n_increasing']}/{n_paired}",
             transform=axC.transAxes, ha="right", va="top", fontsize=6.5, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", lw=0.6))
    # A linear centre preserves small changes. Logarithmic tails show every
    # observation at its true value without capping the largest increase.
    axC.set_xscale("symlog", linthresh=60, linscale=1.12)
    axC.set_xlim(-114, 1490)
    axC.set_xticks([-100, -50, -25, 0, 25, 50, 100, 250, 500, 1000])
    axC.xaxis.set_major_formatter(mticker.ScalarFormatter())
    axC.xaxis.set_minor_locator(mticker.NullLocator())
    axC.set_ylim(-99, 179)
    assert len(pc) == n_paired == 86 and np.all((dc > -102) & (dc < 1490) & (dl > -99) & (dl < 179))
    axC.set_xlabel("K70/K74 ASDR Change, 2000–04 to ≥2015 (%)")
    axC.set_ylabel("Liver Cancer ASDR Change (%)")
    axC.set_title("Global Divergence: K70/K74 vs Liver Cancer", fontsize=7.5)

    # Panel D: Pooled Surgical HCC Histopathology (N = 461)
    axD = fig.add_subplot(gs_bot[0, 1])
    panel_label(axD, "D", x=-0.24, y=1.08)
    et_order = ["Other/None", "Metabolic / MetALD", "Alcohol", "Viral (HBV/HCV)"]
    et_disp = ["Other / None\n(n=115)", "Metabolic /\nMetALD (n=57)", "Alcohol\n(n=85)", "Viral\n(n=204)"]
    pb = ish["pooled"]["by_etiology_group"]
    y_h = np.arange(len(et_order))[::-1]
    min_p = np.array([pb[e]["minimal_fibrosis_pct"] for e in et_order])
    mod_p = np.array([pb[e]["non_cirrhotic_pct"] - pb[e]["minimal_fibrosis_pct"] for e in et_order])
    cir_p = np.array([100.0 - pb[e]["non_cirrhotic_pct"] for e in et_order])

    axD.barh(y_h, min_p, height=0.56, color=C_TEAL, label="None/Minimal (F0–F1 / Ishak 0–2)")
    axD.barh(y_h, mod_p, left=min_p, height=0.56, color=C_AMBER, label="Moderate/Bridging (F2–F3 / Ishak 3–4)")
    axD.barh(y_h, cir_p, left=min_p + mod_p, height=0.56, color=C_NAVY, label="Cirrhosis (F4 / Ishak 5–6)")
    for i, e in enumerate(et_order):
        yi = y_h[i]
        nc = pb[e]["non_cirrhotic_pct"]
        if min_p[i] >= 12:
            axD.text(min_p[i] / 2, yi, f"{rhu(min_p[i], 0)}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        axD.text(min_p[i] + mod_p[i] + cir_p[i] / 2, yi, f"{rhu(cir_p[i], 0)}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        axD.text(102.0, yi, f"{rhu(nc, 1)}% NC", ha="left", va="center", fontsize=6.5, fontweight="bold", color=C_VERM if nc >= 60 else C_SLATE)
    axD.set_yticks(y_h)
    axD.set_yticklabels(et_disp, fontsize=6.5)
    axD.set_xlim(0, 128)
    axD.set_xticks([0, 25, 50, 75, 100])
    axD.set_xlabel("Background Liver Fibrosis (%)")
    axD.set_title("Resected HCC Histology (N=461; χ² P<0.001)", fontsize=7.4)
    # Place legend cleanly in dedicated bottom band below x-axis label
    fig.legend(handles=axD.get_legend_handles_labels()[0], labels=axD.get_legend_handles_labels()[1],
               loc="lower center", bbox_to_anchor=(0.73, 0.008), ncol=1, frameon=False, fontsize=6.5)

    save_fig(fig, "Figure_5", copy_to_sub=True)


# =============================================================================
# SUPPLEMENTARY FIGURE S1: LSM >=12 kPa Calibration Drift + Sensitivity Audit
# =============================================================================
def make_figure_s1() -> None:
    fig = plt.figure(figsize=(W_IN, 106.0 / 25.4))
    gs = GridSpec(1, 2, figure=fig, left=0.085, right=0.97, top=0.90, bottom=0.14, wspace=0.48, width_ratios=[1.0, 1.02])

    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A", x=-0.16, y=1.09)
    cal12 = M12["calibration_temporal"]["lsm12"]
    axA.plot([0, 26], [0, 26], "--", color="#64748B", lw=0.9, label="Ideal calibration")
    for nm, col, mk in [("SAFE", C_TEAL, "o"), ("FIB-4", C_VERM, "s"), ("NFS", C_BLUE, "^"), ("APRI", C_AMBER, "D")]:
        decs = cal12[nm]["deciles"]
        axA.plot([d["pred"] * 100 for d in decs], [d["obs"] * 100 for d in decs], color=col, marker=mk, ms=3.5, lw=1.25,
                 label=f"{nm} (CITL +{rhu(cal12[nm]['citl_intercept']['est'],2)}, O:E {rhu(cal12[nm]['observed_expected_ratio']['est'],2)})")
    axA.set_xlim(0, 24)
    axA.set_ylim(0, 28)
    axA.set_xlabel("Predicted F3–F4 Risk, 2017–2020 (%)")
    axA.set_ylabel("Observed 2021–2023 F3–F4 Risk (%)")
    axA.set_title("Temporal Calibration Drift (LSM ≥12 kPa)", fontsize=7.5)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)

    axB = fig.add_subplot(gs[0, 1])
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
    axB.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    axB.set_xlim(0, 74)
    axB.set_xlabel("cACLD False-Negative Rate (FNR, %)")
    axB.set_title("Sensitivity: Dual-Weight & Quality Tracks", fontsize=7.5)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)

    save_fig(fig, "Figure_S1", copy_to_sub=False)


# =============================================================================
# SUPPLEMENTARY FIGURE S2: Restricted Cubic Splines + FIB-4 <1.30 Subgroups
# =============================================================================
def make_figure_s2() -> None:
    fig = plt.figure(figsize=(W_IN, 108.0 / 25.4))
    gs = GridSpec(1, 2, figure=fig, left=0.085, right=0.835, top=0.90, bottom=0.14, wspace=0.66, width_ratios=[1.0, 0.90])

    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A", x=-0.16, y=1.09)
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
    axA.set_title("SAFE Dose–Response vs Mortality", fontsize=7.5)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)

    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B", x=-0.42, y=1.09)
    sg = M3["fib4_low_subgroups"]
    items = [
        ("Overall (SAFE ≥0)", sg["overall_fib4_lt130"]["all_cause_safe_ge0"]["safe_ge0"], C_VERM),
        ("Overall (SAFE ≥100)", sg["overall_fib4_lt130"]["all_cause_safe_tier"]["ge100"], C_NAVY),
        ("BMI ≥30 (SAFE ≥0)", sg["obese"]["all_cause_safe_ge0"]["safe_ge0"], C_VERM),
        ("BMI ≥30 (SAFE ≥100)", sg["obese"]["all_cause_safe_tier"]["ge100"], C_NAVY),
        ("Alcohol (SAFE ≥0)", sg["alc_modheavy"]["all_cause_safe_ge0"]["safe_ge0"], C_VERM),
        ("Age <65 y (SAFE ≥0)", sg["age_lt65"]["all_cause_safe_ge0"]["safe_ge0"], C_VERM),
        ("Age <65 y (SAFE ≥100)", sg["age_lt65"]["all_cause_safe_tier"]["ge100"], C_NAVY),
        ("Age ≥65 y (SAFE ≥100)", sg["age_ge65"]["all_cause_safe_tier"]["ge100"], C_BLUE),
        ("Diabetes (SAFE ≥100 vs both low)", sg["t2dm"]["all_cause_safe_tier"]["ge100"], C_TEAL),
    ]
    y = np.arange(len(items))[::-1]
    axB.axvline(1.0, color="#64748B", linestyle="--", lw=0.8)
    for i, (lbl, obj, col) in enumerate(items):
        yi = y[i]
        axB.errorbar(obj["hr"], yi, xerr=[[max(obj["hr"] - obj["lo"], 0)], [max(obj["hi"] - obj["hr"], 0)]],
                     fmt="o", color=col, ms=4.2, elinewidth=1.0, capsize=2.0)
        axB.text(1.04, yi, f"{rhu(obj['hr'],2)} ({rhu(obj['lo'],2)}–{rhu(obj['hi'],2)})",
                 transform=axB.get_yaxis_transform(), va="center", ha="left", fontsize=6.5, color="#1F2933", clip_on=False)
    axB.set_xscale("log")
    axB.set_xlim(0.55, 5.2)
    axB.set_xticks([1, 2, 3, 5])
    axB.set_xticklabels(["1", "2", "3", "5"])
    axB.xaxis.set_minor_formatter(mticker.NullFormatter())
    axB.set_yticks(y)
    axB.set_yticklabels([x[0] for x in items], fontsize=6.5)
    axB.set_xlabel("Adjusted All-Cause HR (Log Scale)")
    axB.set_title("Subgroups Inside FIB-4 <1.30", fontsize=7.5)

    save_fig(fig, "Figure_S2", copy_to_sub=False)


def main() -> None:
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_4()
    make_figure_5()
    make_figure_s1()
    make_figure_s2()
    print("All 7 refined publication vector PDFs and 300-DPI PNG previews generated.")


if __name__ == "__main__":
    main()
