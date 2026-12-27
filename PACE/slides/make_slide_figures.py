#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the PACE Beamer slides.

All estimates, standard errors, significance stars, and scatter/covariance data
are loaded dynamically from `datas/panel/econometric_results.json` (single source
of truth produced by `datas/run_econometrics.py`).

Color palette strictly matches `sty-sine/colorCommands.sty`:
  - KleinBlue  : #002FA7
  - Red        : #80011F
  - Teal       : #008B8E
  - Blue       : #2171B5
  - DarkGrey   : #76777B
  - LightGrey  : #E5DDD7
"""

from __future__ import annotations

import json
import os

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# Palette matching sine Beamer theme
KLEIN = "#002FA7"
RED = "#80011F"
TEAL = "#008B8E"
BLUE = "#2171B5"
DARK_GREY = "#55575B"
MID_GREY = "#9A9C9F"
LIGHT_GREY = "#E5DDD7"
BG_TINT = "#F7F5F2"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "datas")
RESULTS_JSON = os.path.join(DATA_DIR, "panel", "econometric_results.json")
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def load_results() -> dict:
    with open(RESULTS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["LXGW WenKai", "PingFang SC", "Hiragino Sans GB", "Helvetica Neue", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.7,
        "axes.grid": False,
        "axes.axisbelow": True,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
    })


def clean_ax(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(direction="out", length=3, width=0.7, color="#555555")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.45)


# ---------------------------------------------------------------------------
# Figure 0b: Pre-Patch Baselines Across Skill Tiers (Win Rate & Pick Rate)
# ---------------------------------------------------------------------------
def make_fig0b_prepatch_baselines(res: dict) -> None:
    base = res["baselines"]
    tiers = ["1", "3", "4", "5"]
    x = np.arange(len(tiers))
    xlabels = ["$m=1$\nAll Tiers", "$m=3$\n1350+", "$m=4$\nTop Ranked", "$m=5$\nTop-1000 Apex"]

    series_spec = [
        ("增强", "Buff (N=36)",    KLEIN, "s-",  7.0),
        ("削弱", "Nerf (N=24)",    RED,   "o-",  7.0),
        ("平衡", "Balance (N=37)", TEAL,  "D-",  6.5),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.05), dpi=300)
    plt.subplots_adjust(wspace=0.24)

    # Panel A: Pre-Patch Win Rate (%)
    ax0 = axes[0]
    clean_ax(ax0, grid_axis="y")
    ax0.axhline(50.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
    ax0.text(1.50, 49.86, "50% Fairness Benchmark", fontsize=7.6, color="#555555", va="top", ha="center")

    win_offsets = {
        "增强": [(0, -13), (0, -13), (0, -13), (0, -13)],
        "削弱": [(0, 10),  (0, 10),  (0, 10),  (-14, -12)],
        "平衡": [(0, 10),  (0, -13), (0, -13), (8, 10)],
    }
    for key, label, col, fmt, ms in series_spec:
        ys = [base[t][key]["win"] for t in tiers]
        ax0.plot(x, ys, fmt, color=col, markersize=ms, linewidth=2.1,
                 markerfacecolor="white" if key == "平衡" else col,
                 markeredgewidth=1.6, label=label, zorder=3)
        for xi, yi, (dx, dy) in zip(x, ys, win_offsets[key]):
            ax0.annotate(
                f"{yi:.1f}%", xy=(xi, yi), xytext=(dx, dy),
                textcoords="offset points", fontsize=8.0, fontweight="bold",
                color=col, ha="center", va="center", zorder=4,
            )

    ax0.set_title("A. Pre-Patch Win Rate $W$ (%)", pad=7, fontsize=10.0, fontweight="bold", color="#1A1A1A")
    ax0.set_xticks(x)
    ax0.set_xticklabels(xlabels, fontsize=8.2)
    ax0.set_ylabel("7-Day Mean Win Rate (%)", fontsize=8.5, fontweight="bold")
    ax0.set_ylim(47.8, 53.6)
    ax0.set_xlim(-0.35, 3.42)

    # Panel B: Pre-Patch Pick Rate (%)
    ax1 = axes[1]
    clean_ax(ax1, grid_axis="y")
    ax1.axhline(7.5, color="#777777", linestyle=":", linewidth=1.0, zorder=1)
    ax1.text(3.32, 7.95, "~7.5% Role Mean", fontsize=7.5, color="#666666", va="bottom", ha="right")

    pick_offsets = {
        "增强": [(0, -13), (0, -13), (0, -13), (0, -13)],
        "削弱": [(0, 11),  (0, 10),  (0, 10),  (-4, 11)],
        "平衡": [(0, 0),   (0, -13), (-16, 10), (4, -15)],
    }
    for key, label, col, fmt, ms in series_spec:
        ys = [base[t][key]["pick"] for t in tiers]
        ax1.plot(x, ys, fmt, color=col, markersize=ms, linewidth=2.1,
                 markerfacecolor="white" if key == "平衡" else col,
                 markeredgewidth=1.6, label=label, zorder=3)
        for xi, yi, (dx, dy) in zip(x, ys, pick_offsets[key]):
            if key == "平衡" and xi == 0:
                continue  # avoid crowding at m=1 where 7.2/7.6/8.1 sit within 0.9pp
            ax1.annotate(
                f"{yi:.1f}%", xy=(xi, yi), xytext=(dx, dy),
                textcoords="offset points", fontsize=8.0, fontweight="bold",
                color=col, ha="center", va="center", zorder=4,
            )

    # Highlight Apex overheating jump
    ax1.annotate(
        "Apex Overheating\n(2.3× role mean)",
        xy=(2.94, 17.25), xytext=(1.55, 17.2),
        fontsize=7.8, fontweight="bold", color=RED, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, connectionstyle="arc3,rad=-0.08"),
        zorder=5,
    )

    ax1.set_title("B. Pre-Patch Pick Rate $P$ (%)", pad=7, fontsize=10.0, fontweight="bold", color="#1A1A1A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.2)
    ax1.set_ylabel("7-Day Mean Pick Rate (%)", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(1.5, 20.6)
    ax1.set_xlim(-0.35, 3.42)

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, 1.09), frameon=False, fontsize=8.8,
    )
    fig.savefig(os.path.join(OUT_DIR, "fig0b_prepatch_baselines.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1a: RQ1 Academic Schematic with Top-Border Fieldset Frames (Option 2)
#   Sized & scaled for 16:9 Beamer (10.2 x 5.15 in -> 1.0\textwidth ≈ 5.7 in)
#   so matplotlib 12–15 pt renders at crisp 7–8.5 pt readable from the back row.
# ---------------------------------------------------------------------------
def make_fig1a_rq1_design(style: str = "fieldset", out_name: str = "fig1a_rq1_design.pdf") -> None:
    fig = plt.figure(figsize=(10.2, 5.20), dpi=300)

    # Background layer for clean fieldset container frames
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0, 100)
    ax_bg.set_ylim(0, 100)
    ax_bg.axis("off")

    def draw_fieldset(
        x0: float, y0: float, w: float, h: float,
        title: str, col: str, border_soft: str,
        right_note: str | None = None,
    ) -> None:
        card = patches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            facecolor=(1, 1, 1, 0.82), edgecolor=border_soft, linewidth=1.35, zorder=1,
        )
        ax_bg.add_patch(card)
        ax_bg.text(
            x0 + 2.2, y0 + h, f"  {title}  ",
            fontsize=13.2, fontweight="bold", color=col, va="center", ha="left", zorder=4,
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none"),
        )
        if right_note:
            ax_bg.text(
                x0 + w - 2.2, y0 + h, f"  {right_note}  ",
                fontsize=10.2, color=DARK_GREY, va="center", ha="right", zorder=4,
                bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none"),
            )

    draw_fieldset(
        0.8, 52.0, 98.4, 44.5,
        "1. Dynamic Event Study (N = 97 Patches)",
        col=KLEIN, border_soft="#8DA6D8",
        right_note="Outcomes: $\\widetilde{W}, \\widetilde{P}, B$  ·  Event × Tier FE  ·  Hero SEs",
    )
    draw_fieldset(
        0.8, 1.2, 48.0, 45.8,
        "2. Dose-Response (N = 96)",
        col=TEAL, border_soft="#7BBCC0",
    )
    draw_fieldset(
        51.2, 1.2, 48.0, 45.8,
        "3. Combat Mediation (Nerfs, N = 24)",
        col=RED, border_soft="#C78F9B",
    )

    # ------------------------------------------------------------------
    # Top Panel: Rich Event-Study Timeline with Illustrative CI Bars
    # ------------------------------------------------------------------
    ax_top = fig.add_axes([0.025, 0.535, 0.95, 0.39], zorder=2)
    ax_top.set_xlim(-15.5, 30.5)
    ax_top.set_ylim(-0.82, 1.48)
    ax_top.axis("off")

    # Window bands
    ax_top.axvspan(-14.2, -7.5, ymin=0.23, ymax=0.80, color=LIGHT_GREY, alpha=0.45, zorder=0)
    ax_top.axvspan(-7.5, -0.5, ymin=0.23, ymax=0.80, color=TEAL, alpha=0.13, zorder=0)
    ax_top.axvspan(-0.5, 7.5, ymin=0.23, ymax=0.80, color=KLEIN, alpha=0.08, zorder=0)
    ax_top.axvspan(21.2, 29.2, ymin=0.23, ymax=0.80, color=RED, alpha=0.07, zorder=0)

    # Axis arrow
    ax_top.annotate(
        "", xy=(30.0, 0.0), xytext=(-15.0, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.50", color="#444444", lw=1.3),
        zorder=2,
    )
    ax_top.text(29.8, -0.18, "Days ($k$)", fontsize=10.0, fontweight="bold", color=DARK_GREY, ha="right", va="top")

    # Patch Day divider
    ax_top.plot([-0.5, -0.5], [-0.22, 1.12], color=RED, linestyle="--", linewidth=1.6, zorder=3)
    ax_top.text(-0.5, 1.18, "Patch Day ($k = 0$)", fontsize=10.8, fontweight="bold", color=RED, ha="center", va="bottom")

    # Re-patch cutoff divider
    ax_top.plot([21.2, 21.2], [-0.22, 1.06], color=RED, linestyle=":", linewidth=1.7, zorder=3)
    ax_top.text(21.2, 1.14, "Re-patch cutoff ($k \\leq k_{\\max}$)", fontsize=10.4, fontweight="bold",
                color=RED, ha="center", va="bottom")
    ax_top.text(25.2, 0.44, "Truncated if\nre-patched", fontsize=9.8, color=RED, alpha=0.9,
                ha="center", va="center", fontweight="bold")

    # Illustrative estimated trajectory with 95% CI error bars
    tx = np.array([-11.0, -4.0, 1.5, 5.5, 11.2, 17.8])
    ty = np.array([0.04, 0.0, 0.48, 0.72, 0.80, 0.88])
    tse = np.array([0.14, 0.0, 0.16, 0.18, 0.19, 0.20])
    ax_top.errorbar(
        tx, ty, yerr=tse, fmt="o-", color=KLEIN, markersize=6.2, linewidth=2.1,
        capsize=3.2, capthick=1.2, elinewidth=1.3, zorder=4,
    )
    ax_top.plot([17.8, 25.0], [0.88, 0.90], "--", color=MID_GREY, linewidth=1.5, alpha=0.75, zorder=3)
    ax_top.text(10.8, 1.12, "Estimated path $\\hat{\\beta}_b$ (95% CI)", fontsize=10.4,
                color=KLEIN, fontweight="bold", ha="center")

    # Window labels
    ticks = [
        (-11.0, "Pre-Trend\n[-14, -8]", DARK_GREY),
        (-4.0,  "Baseline = 0\n[-7, -1]", TEAL),
        (1.5,   "Impact\n[0, 3]", KLEIN),
        (5.5,   "Wk 1\n[4, 7]", KLEIN),
        (11.2,  "Wk 2\n[8, 14]", KLEIN),
        (17.8,  "Long-Run\n[15, 28]", KLEIN),
    ]
    for pos, lbl, col in ticks:
        ax_top.plot([pos, pos], [-0.06, 0.06], color="#444444", lw=1.1, zorder=3)
        ax_top.text(pos, -0.15, lbl, fontsize=9.8, color=col,
                    fontweight="bold" if col != DARK_GREY else "normal",
                    ha="center", va="top", linespacing=1.15)

    # First-week bracket
    ax_top.plot([0.0, 0.0, 7.2, 7.2], [-0.55, -0.64, -0.64, -0.55], color=TEAL, lw=1.4, zorder=3)
    ax_top.text(3.6, -0.71, "First-week shift $[1, 7]$ feeds Steps 2 & 3",
                fontsize=10.2, fontweight="bold", color=TEAL, ha="center", va="top")

    # ------------------------------------------------------------------
    # Bottom-Left: 2. Dose-Response (Richer Scatter + CI + Structured Text)
    # ------------------------------------------------------------------
    ax_bl_plot = fig.add_axes([0.062, 0.105, 0.155, 0.275], zorder=2)
    clean_ax(ax_bl_plot, grid_axis=None)
    rng = np.random.default_rng(7)
    sx = np.linspace(-0.45, 0.45, 24)
    sy = 2.0 * sx + rng.normal(0, 0.26, size=len(sx))
    xx = np.linspace(-0.48, 0.48, 50)
    yy = 2.0 * xx
    ci = 0.14 + 0.35 * np.abs(xx)
    ax_bl_plot.axhline(0, color="#BBBBBB", lw=0.8, ls=":")
    ax_bl_plot.axvline(0, color="#BBBBBB", lw=0.8, ls=":")
    ax_bl_plot.fill_between(xx, yy - ci, yy + ci, color=KLEIN, alpha=0.14, zorder=1)
    ax_bl_plot.scatter(sx, sy, s=22, color=TEAL, alpha=0.60, edgecolors="none", zorder=2)
    ax_bl_plot.plot(xx, yy, color=KLEIN, lw=2.2, zorder=3)
    ax_bl_plot.text(-0.44, 0.72, "slope $\\hat{\\gamma}_1$", fontsize=10.2, fontweight="bold", color=KLEIN)
    ax_bl_plot.set_xticks([])
    ax_bl_plot.set_yticks([])
    ax_bl_plot.set_xlabel("Intensity $\\rho_e$", fontsize=10.0, fontweight="bold", color=DARK_GREY, labelpad=4)
    ax_bl_plot.set_ylabel("$\\Delta Y_{[1,7]}$", fontsize=10.0, fontweight="bold", color=DARK_GREY, labelpad=4)

    ax_bl_txt = fig.add_axes([0.232, 0.04, 0.245, 0.37], zorder=2)
    ax_bl_txt.set_xlim(0, 10)
    ax_bl_txt.set_ylim(0, 10)
    ax_bl_txt.axis("off")
    ax_bl_txt.text(0.0, 8.6, "$\\Delta Y_{[1,7]} = \\gamma_0 + \\gamma_1\\,\\rho_e + u$",
                   fontsize=11.0, fontweight="bold", color=KLEIN, va="center")
    ax_bl_txt.text(
        0.0, 6.2,
        "• Input: Stage 2 net intensity $\\rho_e$",
        fontsize=10.1, color="#222222", va="center",
    )
    ax_bl_txt.text(
        0.0, 4.1,
        "• Question: Do larger shocks\n  scale win & pick linearly?",
        fontsize=10.1, color="#222222", va="center", linespacing=1.28,
    )
    ax_bl_txt.text(
        0.0, 1.6,
        "• Hero-clustered SEs\n  (excludes 1 next-day hotfix)",
        fontsize=9.6, color=DARK_GREY, va="center", linespacing=1.25,
    )

    # ------------------------------------------------------------------
    # Bottom-Right: 3. Combat Mediation (Richer Bars + Structured Text)
    # ------------------------------------------------------------------
    ax_br_plot = fig.add_axes([0.595, 0.105, 0.125, 0.275], zorder=2)
    ax_br_plot.spines["top"].set_visible(False)
    ax_br_plot.spines["left"].set_visible(False)
    ax_br_plot.spines["bottom"].set_visible(False)
    ax_br_plot.spines["right"].set_color("#444444")
    ax_br_plot.spines["right"].set_linewidth(1.1)
    metrics = ["Dmg/min", "Gold/min", "KDA", "MVP", "Medal"]
    vals = [-0.74, -0.40, -0.56, -0.88, -0.64]
    ypos = np.arange(len(metrics))[::-1]
    ax_br_plot.barh(ypos, vals, height=0.58, color=RED, alpha=0.84, zorder=2)
    ax_br_plot.set_xlim(-1.05, 0.0)
    ax_br_plot.set_xticks([])
    ax_br_plot.set_yticks(ypos)
    ax_br_plot.set_yticklabels(metrics, fontsize=9.8, fontweight="bold", color="#222222")
    ax_br_plot.tick_params(axis="y", length=0, pad=4)
    ax_br_plot.set_xlabel("Wk-1 Nerf Drop", fontsize=10.0, fontweight="bold", color=RED, labelpad=4)

    ax_br_txt = fig.add_axes([0.735, 0.04, 0.245, 0.37], zorder=2)
    ax_br_txt.set_xlim(0, 10)
    ax_br_txt.set_ylim(0, 10)
    ax_br_txt.axis("off")
    ax_br_txt.text(0.0, 8.6, "Stat Cut  →  Output  →  Win",
                   fontsize=10.8, fontweight="bold", color=RED, va="center")
    ax_br_txt.text(
        0.0, 6.2,
        "• Scope: Apex ($m=5$) Nerfs",
        fontsize=10.1, color="#222222", va="center",
    )
    ax_br_txt.text(
        0.0, 4.1,
        "• Question: Why do Nerfs\n  cut win rates on Day 0?",
        fontsize=10.1, color="#222222", va="center", linespacing=1.28,
    )
    ax_br_txt.text(
        0.0, 1.6,
        "• 5 in-match combat metrics\n  over first week $[1, 7]$",
        fontsize=9.6, color=DARK_GREY, va="center", linespacing=1.25,
    )

    fig.savefig(os.path.join(OUT_DIR, out_name))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Stacked Event-Study Dynamic Trajectories (RQ1, Table 2)
# ---------------------------------------------------------------------------
def make_fig1_event_study(res: dict) -> None:
    x = np.arange(6)
    xlabels = ["Pre\n[-14,-8]", "Base\n[-7,-1]", "Impact\n[0,3]", "Wk 1\n[4,7]", "Wk 2\n[8,14]", "Long-Run\n[15,28]"]
    es = res["rq1_event_study"]

    def extract_series(mode: str, direction: str, metric: str):
        bins = es[mode][direction][metric]["bins"]
        order = ["[-14,-8]", None, "[0,3]", "[4,7]", "[8,14]", "[15,28]"]
        y = np.array([0.0 if b is None else bins[b]["coef"] for b in order], dtype=float)
        se = np.array([0.0 if b is None else bins[b]["se"] for b in order], dtype=float)
        st = ["" if b is None else bins[b]["stars"] for b in order]
        return y, se, st

    bw1_y, bw1_se, bw1_st = extract_series("1", "增强", "dev_win")
    bw5_y, bw5_se, bw5_st = extract_series("5", "增强", "dev_win")

    bp1_y, bp1_se, bp1_st = extract_series("1", "增强", "dev_pick")
    bp5_y, bp5_se, bp5_st = extract_series("5", "增强", "dev_pick")
    bp5_base = res["baselines"]["5"]["增强"]["pick"]
    bp5_pct = bp5_y[5] / bp5_base * 100.0

    nw1_y, nw1_se, nw1_st = extract_series("1", "削弱", "dev_win")
    nw5_y, nw5_se, nw5_st = extract_series("5", "削弱", "dev_win")
    nw_ratio = abs(nw5_y[5] / nw1_y[5])

    nb1_y, nb1_se, _ = extract_series("1", "削弱", "ban")
    nb5_y, nb5_se, nb5_st = extract_series("5", "削弱", "ban")

    data = {
        "buff_win": {
            "title": "A. Buff Win ($\\Delta\\widetilde{W}$): Mastery Lag (Dip $\\to$ Recovery)",
            "m1_y": bw1_y, "m1_se": bw1_se,
            "m5_y": bw5_y, "m5_se": bw5_se,
            "note": (f"Mass Mastery Climb: {bw1_y[2]:+.2f}{bw1_st[2]} → {bw1_y[5]:+.2f}{bw1_st[5]}",
                     (5, bw1_y[5]), (1.68, 1.56), TEAL),
            "note2": (f"Apex Matures: {bw5_y[2]:+.2f} → {bw5_y[5]:+.2f}{bw5_st[5]}",
                      (5, bw5_y[5]), (2.35, -0.62), KLEIN),
            "ylim": (-0.85, 1.92),
        },
        "buff_pick": {
            "title": "B. Buff Pick ($\\Delta\\widetilde{P}$): Overshoot vs. Apex Lock-In",
            "m1_y": bp1_y, "m1_se": bp1_se,
            "m5_y": bp5_y, "m5_se": bp5_se,
            "note": (f"Mass Wk-1 Overshoot: {bp1_y[3]:+.2f}{bp1_st[3]} → {bp1_y[5]:+.2f}{bp1_st[5]}",
                     (3, bp1_y[3]), (1.68, -1.28), TEAL),
            "note2": (f"Apex Lock-In: {bp5_y[5]:+.2f}{bp5_st[5]} (+{bp5_pct:.0f}%)",
                      (5, bp5_y[5]), (1.68, 5.25), KLEIN),
            "ylim": (-1.75, 6.20),
        },
        "nerf_win": {
            "title": "C. Nerf Win ($\\Delta\\widetilde{W}$): Day-0 Step-Drop",
            "m1_y": nw1_y, "m1_se": nw1_se,
            "m5_y": nw5_y, "m5_se": nw5_se,
            "note": (f"Day-0 Drop (no rebound): {nw1_y[2]:+.2f}{nw1_st[2]}",
                     (2, nw1_y[2]), (1.68, 0.48), TEAL),
            "note2": (f"{nw_ratio:.1f}x Deeper Apex Drop: {nw5_y[5]:+.2f}{nw5_st[5]}",
                      (5, nw5_y[5]), (1.72, -2.42), KLEIN),
            "ylim": (-2.75, 1.10),
        },
        "nerf_ban": {
            "title": "D. Nerf Ban ($\\Delta B$): Ban Belief Inertia",
            "m1_y": nb1_y, "m1_se": nb1_se,
            "m5_y": nb5_y, "m5_se": nb5_se,
            "note": None,
            "note2": (f"4-Wk Ban Unwind: {nb5_y[2]:+.2f}{nb5_st[2]} → {nb5_y[5]:+.2f}{nb5_st[5]}",
                      (5, nb5_y[5]), (1.65, -14.8), RED),
            "ylim": (-17.0, 3.8),
        },
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 4.45), dpi=300)
    plt.subplots_adjust(wspace=0.18, hspace=0.45)

    keys = ["buff_win", "buff_pick", "nerf_win", "nerf_ban"]
    for idx, key in enumerate(keys):
        ax = axes[idx // 2, idx % 2]
        d = data[key]
        clean_ax(ax, grid_axis="y")

        ax.axvspan(-0.4, 1.5, color=LIGHT_GREY, alpha=0.22, zorder=0)
        ax.axvline(1.5, color=RED, linestyle="--", linewidth=0.95, alpha=0.8, zorder=1)
        ax.axhline(0, color="#444444", linewidth=0.8, zorder=1)

        ax.errorbar(
            x - 0.07, d["m1_y"], yerr=1.96 * d["m1_se"],
            fmt="s-", color=TEAL, markerfacecolor="white", markeredgewidth=1.2,
            markersize=4.6, linewidth=1.5,
            capsize=2.4, capthick=1.0, elinewidth=1.0, alpha=0.95,
            label="$m=1$ All Ranked", zorder=3,
        )
        ax.errorbar(
            x + 0.07, d["m5_y"], yerr=1.96 * d["m5_se"],
            fmt="o-", color=KLEIN, markersize=4.8, linewidth=1.7,
            capsize=2.4, capthick=1.1, elinewidth=1.1,
            label="$m=5$ Top-1000 Apex", zorder=4,
        )

        if d["note"] is not None:
            txt, xy, xytext, col = d["note"]
            ax.annotate(
                txt, xy=xy, xytext=xytext,
                fontsize=7.3, fontweight="bold", color=col, linespacing=1.2,
                arrowprops=dict(arrowstyle="->", color=col, lw=0.85, connectionstyle="arc3,rad=0.10"),
            )
        if d["note2"] is not None:
            txt2, xy2, xytext2, col2 = d["note2"]
            ax.annotate(
                txt2, xy=xy2, xytext=xytext2,
                fontsize=7.3, fontweight="bold", color=col2, linespacing=1.2,
                arrowprops=dict(arrowstyle="->", color=col2, lw=0.85, connectionstyle="arc3,rad=-0.10"),
            )

        ax.set_title(d["title"], pad=6, fontsize=9.2, fontweight="bold", color="#1A1A1A")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.3)
        ax.set_ylim(d["ylim"])
        ax.set_xlim(-0.45, 5.45)

        if idx % 2 == 0:
            ax.set_ylabel("Effect vs. [-7, -1] (pp)", fontsize=8.3, fontweight="bold")
        if idx == 0:
            ax.text(1.42, d["ylim"][1] * 0.88, "Patch Day", fontsize=6.9, color=RED, ha="right")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2,
        bbox_to_anchor=(0.5, 1.03), frameon=False, fontsize=8.5,
    )
    fig.savefig(os.path.join(OUT_DIR, "fig1_event_study.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Continuous Dose-Response Scatter + OLS Fit (RQ1)
# ---------------------------------------------------------------------------
def make_fig2_dose_response(res: dict) -> None:
    dr = res["rq1_dose_response"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.25), dpi=300)
    plt.subplots_adjust(wspace=0.25)

    w1, w5 = dr["1"]["dev_win"], dr["5"]["dev_win"]
    p1, p5 = dr["1"]["dev_pick"], dr["5"]["dev_pick"]
    pick_ratio = p5["beta"] / p1["beta"]

    specs = [
        ("dev_win", "A. Win Rate ($\\Delta\\widetilde{W}_{[1,7]}$, pp)", (-3.8, 4.2),
         f"$m=1$: {w1['beta']:+.2f}{w1['stars']}", f"$m=5$: {w5['beta']:+.2f}{w5['stars']}",
         f"Consistent Win Slope\n({w1['beta']:+.2f} vs. {w5['beta']:+.2f})", TEAL),
        ("dev_pick", "B. Pick Rate ($\\Delta\\widetilde{P}_{[1,7]}$, pp)", (-6.5, 9.5),
         f"$m=1$: {p1['beta']:+.2f}{p1['stars']}", f"$m=5$: {p5['beta']:+.2f}{p5['stars']}",
         f"{pick_ratio:.2f}x Higher Apex\nPick Elasticity", KLEIN),
    ]

    xgrid = np.linspace(-0.75, 0.75, 100)
    for idx, (metric, title, ylim, l1, l5, callout, ccol) in enumerate(specs):
        ax = axes[idx]
        clean_ax(ax, grid_axis="y")
        ax.axhline(0, color="#888888", linewidth=0.7, linestyle=":")
        ax.axvline(0, color="#888888", linewidth=0.7, linestyle=":")

        for m, col, lbl, mk, ls in [
            ("1", TEAL, l1, "s", "--"),
            ("5", KLEIN, l5, "o", "-"),
        ]:
            entry = dr[m][metric]
            pts = entry["points"]
            x = np.array([pt["x"] for pt in pts], dtype=float)
            y = np.array([pt["y"] for pt in pts], dtype=float)
            slope = entry["beta"]
            intercept = entry["intercept"]
            yfit = intercept + slope * xgrid

            # Exact hero-clustered 95% confidence band from statsmodels cov_params
            cov_m = np.array(entry["cov_matrix"], dtype=float)
            se_fit = np.sqrt(np.maximum(0.0, cov_m[0, 0] + 2.0 * cov_m[0, 1] * xgrid + cov_m[1, 1] * (xgrid ** 2)))
            ci = 1.96 * se_fit

            if m == "1":
                ax.scatter(x, y, s=18, facecolors="none", edgecolors=col, linewidths=0.8, alpha=0.45, marker=mk, zorder=2)
            else:
                ax.scatter(x, y, s=16, color=col, alpha=0.30, marker=mk, edgecolors="none", zorder=2)
            ax.fill_between(xgrid, yfit - ci, yfit + ci, color=col, alpha=0.12, zorder=2)
            ax.plot(xgrid, yfit, color=col, linewidth=1.9, linestyle=ls, label=lbl, zorder=4)

        ax.text(0.77, ylim[0] + 0.08 * (ylim[1] - ylim[0]), callout,
                fontsize=7.1, fontweight="bold", color=ccol, ha="right", va="bottom", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc=BG_TINT, ec=ccol, lw=0.75, alpha=0.92))

        ax.set_title(title, pad=6)
        ax.set_xlabel("Net Relative Patch Intensity ($\\rho_e$)", fontsize=8.3)
        ax.set_ylabel("First-Week Shift $\\Delta Y_{[1,7]}$ (pp)", fontsize=8.3)
        ax.set_xlim(-0.82, 0.82)
        ax.set_ylim(ylim)
        ax.legend(loc="upper left", fontsize=7.6)

    fig.savefig(os.path.join(OUT_DIR, "fig2_dose_response.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: The "Balance Rework Paradox" Across 4 Skill Tiers (RQ2)
# ---------------------------------------------------------------------------
def make_fig3_balance_paradox(res: dict) -> None:
    tiers = ["$m=1$\nAll Tiers", "$m=3$\n1350+", "$m=4$\nTop Ranked", "$m=5$\nTop-1000 Apex"]
    y_pos = np.arange(len(tiers))
    ts = res["rq2_tier_shift"]
    modes = ["1", "3", "4", "5"]

    win_mu = np.array([ts[m]["平衡"]["dev_win_[15,28]"]["coef"] for m in modes], dtype=float)
    win_se = np.array([ts[m]["平衡"]["dev_win_[15,28]"]["se"] for m in modes], dtype=float)
    win_sig = [ts[m]["平衡"]["dev_win_[15,28]"]["stars"] or "n.s." for m in modes]

    pick_mu = np.array([ts[m]["平衡"]["dev_pick_[15,28]"]["coef"] for m in modes], dtype=float)
    pick_se = np.array([ts[m]["平衡"]["dev_pick_[15,28]"]["se"] for m in modes], dtype=float)
    pick_sig = [ts[m]["平衡"]["dev_pick_[15,28]"]["stars"] or "n.s." for m in modes]

    colors = [RED, RED, RED, TEAL]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 2.85), dpi=300, sharey=True)
    plt.subplots_adjust(wspace=0.16)

    for idx, (mu, se, sig, title, xlim, note_txt, note_col) in enumerate([
        (win_mu, win_se, win_sig, "A. Long-Run Win ($\\Delta\\widetilde{W}$, pp)", (-1.45, 1.55),
         "Mass-Tier\nWin Drag", RED),
        (pick_mu, pick_se, pick_sig, "B. Long-Run Pick ($\\Delta\\widetilde{P}$, pp)", (-3.05, 1.75),
         "Persistent\nPick Exit", RED),
    ]):
        ax = axes[idx]
        clean_ax(ax, grid_axis="x")
        ax.axvline(0, color="#444444", linewidth=0.85, linestyle="--", zorder=1)
        ax.axhspan(2.55, 3.45, color=TEAL, alpha=0.08, zorder=0)

        ax.barh(y_pos, mu, height=0.52, color=colors, alpha=0.82, edgecolor="none", zorder=2)
        ax.errorbar(
            mu, y_pos, xerr=1.96 * se, fmt="none",
            ecolor="#222222", elinewidth=1.1, capsize=3.0, capthick=1.0, zorder=3,
        )

        for i, (m_val, s_val, sg) in enumerate(zip(mu, se, sig)):
            star_txt = "" if sg == "n.s." else sg
            if i == 3:
                lbl = f"{m_val:+.2f} (Apex Neutral)" if idx == 0 else f"{m_val:+.2f} (n.s.)"
                ax.text(m_val + 1.96 * s_val + 0.06, i, lbl,
                        va="center", ha="left", fontsize=7.3, fontweight="bold", color=TEAL)
            else:
                offset = 0.06 if idx == 0 else 0.08
                lbl = f"{m_val:+.2f}{star_txt}" if star_txt else f"{m_val:+.2f}"
                ax.text(m_val - 1.96 * s_val - offset, i, lbl,
                        va="center", ha="right", fontsize=7.6, fontweight="bold", color=RED)

        ax.text(xlim[1] * 0.62, 1.0, note_txt,
                va="center", ha="center", fontsize=7.4, fontweight="bold", color=note_col,
                bbox=dict(boxstyle="round,pad=0.25", fc="#FDF0F2", ec=note_col, lw=0.75))

        ax.set_title(title, pad=6)
        ax.set_xlim(xlim)
        ax.set_xlabel("Long-Run [15, 28] vs. [-7, -1] (pp)", fontsize=8.0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(tiers, fontsize=8.2, fontweight="bold")
    axes[0].invert_yaxis()

    fig.savefig(os.path.join(OUT_DIR, "fig3_balance_paradox.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Within-Role Peer Spillover (RQ3, Table 4)
# ---------------------------------------------------------------------------
def make_fig4_peer_spillover(res: dict) -> None:
    groups = ["Top-3 Rivals\n(Rank 1–3)", "Mid-Tier\n(Rank 4–10)", "Cold Peers\n(Rank 11+)"]
    x = np.arange(len(groups))
    ps = res["rq3_peer_spillover"]
    gkeys = ["Top3", "Mid", "Cold"]

    def get_vals(mode: str, direction: str):
        d = ps[mode][direction]["pick"]
        return (
            np.array([d[g]["coef"] for g in gkeys], dtype=float),
            np.array([d[g]["se"] for g in gkeys], dtype=float),
            [d[g]["stars"] for g in gkeys],
        )

    nerf_m5, nerf_se5, nerf_st5 = get_vals("5", "削弱")
    buff_m5, buff_se5, buff_st5 = get_vals("5", "增强")
    nerf_m1, nerf_se1, _ = get_vals("1", "削弱")
    buff_m1, buff_se1, _ = get_vals("1", "增强")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.05), dpi=300)
    plt.subplots_adjust(wspace=0.22)
    w = 0.34

    for idx, (m5, se5, m1, se1, title, hi_idx, hi_col, hi_txt, ylim) in enumerate([
        (nerf_m5, nerf_se5, nerf_m1, nerf_se1,
         "A. Focal Nerf: Head Substitution",
         0, RED, f"{nerf_m5[0]:+.3f}{nerf_st5[0]}\nHead Substitution\n({3 * nerf_m5[0]:+.2f} pp total)", (-0.42, 1.15)),
        (buff_m5, buff_se5, buff_m1, buff_se1,
         "B. Focal Buff: Tail Cannibalization",
         2, KLEIN, f"{buff_m5[2]:+.3f}{buff_st5[2]}\nTail Cannibalization\n(Top-3 intact)", (-0.52, 0.72)),
    ]):
        ax = axes[idx]
        clean_ax(ax, grid_axis="y")
        ax.axhline(0, color="#444444", linewidth=0.85)

        c5_list = [hi_col if i == hi_idx else "#8EA4D2" for i in range(3)]
        c1_list = ["#B2D8D8" for _ in range(3)]

        ax.bar(x - w / 2, m5, width=w, color=c5_list, alpha=0.9, label="$m=5$ Top-1000 Apex", zorder=2)
        ax.errorbar(x - w / 2, m5, yerr=1.96 * se5, fmt="none", ecolor="#222222",
                    elinewidth=1.0, capsize=2.8, zorder=3)

        ax.bar(x + w / 2, m1, width=w, color=c1_list, alpha=0.9, label="$m=1$ All Tiers", zorder=2)
        ax.errorbar(x + w / 2, m1, yerr=1.96 * se1, fmt="none", ecolor="#555555",
                    elinewidth=0.9, capsize=2.5, zorder=3)

        val = m5[hi_idx]
        se_v = se5[hi_idx]
        if val > 0:
            ax.text(hi_idx - w / 2 + 0.05, val + 1.96 * se_v + 0.03, hi_txt,
                    ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=hi_col, linespacing=1.2)
        else:
            ax.text(hi_idx - w / 2, val - 1.96 * se_v - 0.03, hi_txt,
                    ha="center", va="top", fontsize=7.4, fontweight="bold", color=hi_col, linespacing=1.2)

        ax.set_title(title, pad=6, fontsize=8.8)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=7.8)
        ax.set_ylim(ylim)
        if idx == 0:
            ax.set_ylabel("Peer $\\Delta P_{[1,7]}$ (pp)", fontsize=8.1, fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.3)

    fig.savefig(os.path.join(OUT_DIR, "fig4_peer_spillover.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Macro Balance Index — Regular Patches vs Season Overhauls (RQ3)
# ---------------------------------------------------------------------------
def make_fig5_macro_balance(res: dict) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 2.75), dpi=300)
    plt.subplots_adjust(wspace=0.36, top=0.84)

    mb = res["rq3_macro_balance"]["baseline"]
    n_reg = mb["5"]["n_reg"]
    n_sea = mb["5"]["n_sea"]

    eff5 = mb["5"]["metrics"]["eff_n"]
    top5 = mb["5"]["metrics"]["top5"]
    p905 = mb["5"]["metrics"]["p90_p10"]
    wsd1 = mb["1"]["metrics"]["win_w_sd"]

    panels = [
        ("Effective Heroes\n($\\Delta N_{\\mathrm{eff}}$, $m=5$)",
         [eff5["reg"]["coef"], eff5["sea"]["coef"]],
         [eff5["reg"]["se"], eff5["sea"]["se"]],
         [f"{eff5['reg']['coef']:+.2f}{eff5['reg']['stars']}", f"{eff5['sea']['coef']:+.2f}{eff5['sea']['stars']}"],
         [RED, TEAL], (-4.8, 25.0)),
        ("Top-5 Monopoly\n($\\Delta\\mathrm{Top\\text{-}5}$, pp, $m=5$)",
         [top5["reg"]["coef"], top5["sea"]["coef"]],
         [top5["reg"]["se"], top5["sea"]["se"]],
         [f"{top5['reg']['coef']:+.2f}{top5['reg']['stars']}", f"{top5['sea']['coef']:+.2f}{top5['sea']['stars']}"],
         [RED, TEAL], (-5.5, 1.7)),
        ("Pick Gap\n($\\Delta(Q_{90}-Q_{10})$, pp, $m=5$)",
         [p905["reg"]["coef"], p905["sea"]["coef"]],
         [p905["reg"]["se"], p905["sea"]["se"]],
         [f"{p905['reg']['coef']:+.2f}{p905['reg']['stars']}", f"{p905['sea']['coef']:+.2f}{p905['sea']['stars']}"],
         [RED, TEAL], (-5.4, 1.4)),
        ("Win Fairness Cost\n($\\Delta\\sigma_W^{\\mathrm{wtd}}$, $m=1$)",
         [wsd1["reg"]["coef"], wsd1["sea"]["coef"]],
         [wsd1["reg"]["se"], wsd1["sea"]["se"]],
         [f"{wsd1['reg']['coef']:+.3f}\n(n.s.)", f"{wsd1['sea']['coef']:+.3f}{wsd1['sea']['stars']}\n(Imbalance)"],
         [DARK_GREY, RED], (-0.04, 0.36)),
    ]

    x = np.array([0, 1])
    xlabels = [f"Regular\n(N={n_reg})", f"Season\n(N={n_sea})"]

    for idx, (title, vals, ses, labels, cols, ylim) in enumerate(panels):
        ax = axes[idx]
        clean_ax(ax, grid_axis="y")
        ax.axhline(0, color="#444444", linewidth=0.85)

        ax.bar(x, vals, width=0.52, color=cols, alpha=0.86, zorder=2)
        ax.errorbar(x, vals, yerr=1.96 * np.array(ses), fmt="none",
                    ecolor="#222222", elinewidth=1.1, capsize=3.5, zorder=3)

        for i, (v, s, lb, c) in enumerate(zip(vals, ses, labels, cols)):
            if v >= 0:
                ax.text(i, v + 1.96 * s + (ylim[1] - ylim[0]) * 0.025, lb,
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c, linespacing=1.15)
            else:
                ax.text(i, v - 1.96 * s - (ylim[1] - ylim[0]) * 0.025, lb,
                        ha="center", va="top", fontsize=7.6, fontweight="bold", color=c, linespacing=1.15)

        ax.set_title(title, pad=6, fontsize=8.3)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.8, fontweight="bold")
        ax.set_ylim(ylim)
        ax.set_xlim(-0.55, 1.55)

    fig.savefig(os.path.join(OUT_DIR, "fig5_macro_balance.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3b: Causal Mechanism Diagram — Single Patch Vector Across Tiers (RQ2)
# ---------------------------------------------------------------------------
def make_fig3b_tier_mechanism_diagram(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.35), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38.8)
    ax.set_aspect("equal")
    ax.axis("off")

    INK = "#1E2229"
    ts = res["rq2_tier_shift"]
    es = res["rq1_event_study"]
    ddd = res["rq2_ddd"]
    base = res["baselines"]
    counts = res["meta"]["direction_counts_ns"]

    # Dynamic numbers from JSON
    bal5_imp = es["5"]["平衡"]["dev_win"]["bins"]["[0,3]"]
    bal5_lr = ts["5"]["平衡"]["dev_win_[15,28]"]
    bal5_ban = ts["5"]["平衡"]["ban_[15,28]"]

    buff5_p = ts["5"]["增强"]["dev_pick_[15,28]"]
    buff5_base = base["5"]["增强"]["pick"]
    buff5_pct = buff5_p["coef"] / buff5_base * 100.0

    nerf5_b = ts["5"]["削弱"]["ban_[15,28]"]
    nerf5_p = ts["5"]["削弱"]["dev_pick_[15,28]"]

    bal_low_w = [ts[m]["平衡"]["dev_win_[15,28]"] for m in ["1", "3", "4"]]
    bal_low_p = [ts[m]["平衡"]["dev_pick_[15,28]"] for m in ["1", "3", "4"]]
    buff1_p = ts["1"]["增强"]["dev_pick_[15,28]"]
    buff1_base = base["1"]["增强"]["pick"]
    buff1_pct = buff1_p["coef"] / buff1_base * 100.0

    nerf3_ps = ts["3"]["削弱"]["dev_pick_[1,7]"]
    nerf4_ps = ts["4"]["削弱"]["dev_pick_[1,7]"]

    ddd_nw = ddd["削弱"]["[15,28]"]["dev_win"]
    ddd_nb = ddd["削弱"]["[15,28]"]["ban"]
    nerf_ratio = abs(ts["5"]["削弱"]["dev_win_[15,28]"]["coef"] / ts["1"]["削弱"]["dev_win_[15,28]"]["coef"])
    buff_ratio = buff5_pct / buff1_pct

    def draw_open_block(x0: float, y_bot: float, y_top: float, title: str,
                        lines: list[tuple[str, str]], col: str) -> None:
        ax.plot([x0, x0], [y_bot, y_top], color=col, linewidth=2.2, solid_capstyle="butt", zorder=3)
        ax.text(x0 + 1.3, y_top - 0.5, title, fontsize=8.4, fontweight="bold",
                color=col, va="top", ha="left", zorder=4)
        yy = y_top - 3.9
        step = (y_top - y_bot - 4.3) / max(len(lines), 1)
        for lead, body in lines:
            ax.text(x0 + 1.3, yy, lead, fontsize=7.35, fontweight="bold",
                    color=col, va="top", ha="left", zorder=4)
            ax.text(x0 + 1.3, yy - 1.65, body, fontsize=7.15,
                    color=INK, va="top", ha="left", zorder=4)
            yy -= step

    # 1. Left Source Node
    src = patches.FancyBboxPatch(
        (0.8, 9.8), 19.2, 18.8,
        boxstyle="round,pad=0.15,rounding_size=0.45",
        facecolor=BG_TINT, edgecolor=DARK_GREY, linewidth=0.9, zorder=2,
    )
    ax.add_patch(src)
    ax.text(1.9, 27.1, "Single Patch Vector $a$", fontsize=8.3, fontweight="bold",
            color=INK, va="top", ha="left", zorder=4)
    src_items = [
        (f"Balance (N={counts['平衡']})", "Base stats ↓ vs. ceiling ↑", TEAL),
        (f"Buff (N={counts['增强']})", "Shock $\\Delta_{\\mathrm{rel}} > 0$ to stats", KLEIN),
        (f"Nerf (N={counts['削弱']})", "Shock $\\Delta_{\\mathrm{rel}} < 0$ (ceiling)", RED),
    ]
    yy = 23.6
    for lbl, desc, c in src_items:
        ax.text(1.9, yy, lbl, fontsize=7.3, fontweight="bold", color=c, va="top", zorder=4)
        ax.text(1.9, yy - 1.6, desc, fontsize=6.95, color=DARK_GREY, va="top", zorder=4)
        yy -= 4.7
    ax.text(10.4, 7.9, "Shared across tiers (Guan & Lei, §6.3)",
            fontsize=6.9, color=DARK_GREY, ha="center", va="center", style="italic")

    # 2. Upper Branch: m=5 Apex
    draw_open_block(
        26.0, 22.8, 37.8,
        "Apex Tier Channel  $Y^{(5)}(a)$  [$m = 5$ Top-1000 Apex]",
        [
            ("Ceiling Extraction", "Players master reworked combos within 1–2 weeks"),
            ("Rapid Nash Shift", "Low learning friction; fast mixed-strategy re-entry"),
            ("Endogenous Ban Buffer", "20%+ pre-patch ban rate cushions demand drops"),
        ],
        col=KLEIN,
    )
    draw_open_block(
        62.2, 22.8, 37.8,
        "Apex Long-Run Outcomes [15, 28]",
        [
            ("2.1 Balance Neutrality",
             f"Win: {bal5_imp['coef']:+.2f}{bal5_imp['stars']} → {bal5_lr['coef']:+.2f} pp (n.s.) | Ban: {bal5_ban['coef']:+.2f}{bal5_ban['stars']}"),
            ("2.2 5x Pick Elasticity",
             f"Buff Pick: {buff5_p['coef']:+.2f}{buff5_p['stars']} pp (+{buff5_pct:.1f}% over {buff5_base:.2f}% base)"),
            ("2.3 Ban-to-Pick Cushion",
             f"Nerf Ban: {nerf5_b['coef']:+.2f}{nerf5_b['stars']} pp → Pick holds ({nerf5_p['coef']:+.2f}, n.s.)"),
        ],
        col=KLEIN,
    )

    # 3. Lower Branch: m in {1,3,4} Mass & Mid Tiers
    bal_w_range = f"{bal_low_w[0]['coef']:+.2f} to {bal_low_w[1]['coef']:+.2f}{bal_low_w[1]['stars']}"
    bal_p_range = f"{bal_low_p[0]['coef']:+.2f}{bal_low_p[0]['stars']} to {bal_low_p[1]['coef']:+.2f}{bal_low_p[1]['stars']} pp"
    draw_open_block(
        26.0, 1.0, 16.0,
        "Mass-Tier Channel  $Y^{(m)}(a)$  [$m \\in \\{1, 3, 4\\}$]",
        [
            ("Floor Sensitivity", "Win rate relies on forgiving base stats & sustain"),
            ("Habit Persistence", "Mastery sunk costs slow pick reallocation"),
            ("Minimal Ban Buffer", "Low pre-patch bans leave demand directly exposed"),
        ],
        col=RED,
    )
    draw_open_block(
        62.2, 1.0, 16.0,
        "Mass-Tier Long-Run Outcomes [15, 28]",
        [
            ("2.1 Mass Stealth Nerf",
             f"Win: {bal_w_range} | Pick: {bal_p_range}"),
            ("2.2 Attenuated Adoption",
             f"Buff Pick: {buff1_p['coef']:+.2f}{buff1_p['stars']} pp (+{buff1_pct:.1f}% over {buff1_base:.2f}% base)"),
            ("2.3 Direct Pick Erosion",
             f"Nerf Pick falls {nerf4_ps['coef']:+.2f}{nerf4_ps['stars']} to {nerf3_ps['coef']:+.2f}{nerf3_ps['stars']} pp (Wk 1, m=3,4)"),
        ],
        col=RED,
    )

    # 4. Center Cross-Tier Contrast
    ax.text(
        62.5, 19.4,
        (
            f"Cross-Tier DDD ($m=5$ vs. $m=1$):   "
            f"$\\Delta\\widetilde{{W}}$ Nerf = {ddd_nw['coef']:+.2f}{ddd_nw['stars']} pp ({nerf_ratio:.1f}x)   ·   "
            f"$\\Delta B$ Nerf = {ddd_nb['coef']:+.2f}{ddd_nb['stars']} pp   ·   "
            f"Buff Lift = {buff_ratio:.1f}x (+{buff5_pct:.1f}% vs. +{buff1_pct:.1f}%)"
        ),
        fontsize=7.0, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4,
    )

    # 5. Connecting Arrows
    ax.annotate("", xy=(25.3, 30.3), xytext=(20.4, 22.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.60",
                                color=KLEIN, lw=1.45, connectionstyle="arc3,rad=-0.15"), zorder=5)
    ax.annotate("", xy=(25.3, 8.5), xytext=(20.4, 16.4),
                arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.60",
                                color=RED, lw=1.45, connectionstyle="arc3,rad=0.15"), zorder=5)
    ax.annotate("", xy=(61.4, 30.3), xytext=(56.8, 30.3),
                arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.60",
                                color=KLEIN, lw=1.45), zorder=5)
    ax.annotate("", xy=(61.4, 8.5), xytext=(56.8, 8.5),
                arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.60",
                                color=RED, lw=1.45), zorder=5)

    fig.savefig(os.path.join(OUT_DIR, "fig3b_tier_mechanism_diagram.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    configure_style()
    results = load_results()
    make_fig0b_prepatch_baselines(results)
    make_fig1a_rq1_design()
    make_fig1_event_study(results)
    make_fig2_dose_response(results)
    make_fig3_balance_paradox(results)
    make_fig3b_tier_mechanism_diagram(results)
    make_fig4_peer_spillover(results)
    make_fig5_macro_balance(results)
    print("Generated 6 JSON-driven figures in", OUT_DIR)
