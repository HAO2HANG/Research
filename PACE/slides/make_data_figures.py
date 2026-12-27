#!/usr/bin/env python3
"""Generate Option A (Annotated Live Website Screenshots) and Option C (Pure-Vector
Timeline + Two-Stage Parser Worked Examples) figures for Section 2 of the PACE slides.

Matches the visual system of `make_slide_figures.py`.
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Palette matching sine Beamer theme & make_slide_figures.py
KLEIN = "#002FA7"
RED = "#80011F"
TEAL = "#008B8E"
BLUE = "#2171B5"
DARK_GREY = "#55575B"
MID_GREY = "#9A9C9F"
LIGHT_GREY = "#E5DDD7"
BG_TINT = "#F7F5F2"
INK = "#1E2229"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "datas")
OUT_DIR = os.path.join(BASE_DIR, "figures")
RAW_DIR = os.path.join(OUT_DIR, "raw_screenshots")
os.makedirs(RAW_DIR, exist_ok=True)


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
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
    })


def prepare_cropped_screenshots() -> tuple[np.ndarray, np.ndarray]:
    hs_path = os.path.join(RAW_DIR, "src_herostats.png")
    pn_path = os.path.join(RAW_DIR, "src_patchnote.png")

    hs = Image.open(hs_path).convert("RGB")
    hs_crop = hs.crop((18, 26, 1006, 540))
    hs_crop.save(os.path.join(RAW_DIR, "crop_herostats.png"))

    pn = Image.open(pn_path).convert("RGB")
    pn_crop = pn.crop((152, 4, 865, 522))
    pn_crop.save(os.path.join(RAW_DIR, "crop_patchnote.png"))

    return np.asarray(hs_crop), np.asarray(pn_crop)


def _draw_pill(ax: plt.Axes, x: float, y: float, text: str, fc: str, tc: str = "white",
               fontsize: float = 8.0, pad_y: float = 0.28) -> None:
    ax.text(
        x, y, text,
        fontsize=fontsize, fontweight="bold", color=tc, va="center", ha="left", zorder=6,
        bbox=dict(boxstyle=f"round,pad={pad_y},rounding_size=0.35", facecolor=fc, edgecolor="none"),
    )


def make_fig0a_annotated_sources() -> None:
    hs_arr, pn_arr = prepare_cropped_screenshots()

    fig, ax = plt.subplots(figsize=(11.6, 4.95), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42.6)
    ax.set_aspect("equal")
    ax.axis("off")

    # ------------------------------------------------------------------
    # Left column: Two cropped live website screenshots with hairline frames
    # ------------------------------------------------------------------
    x0, x1 = 0.5, 51.5

    # Top screenshot: pvp.mcxssg.net/heroes
    y_top_bot, y_top_top = 21.8, 41.0
    card_top = patches.FancyBboxPatch(
        (x0, y_top_bot), x1 - x0, y_top_top - y_top_bot,
        boxstyle="round,pad=0.18,rounding_size=0.7",
        facecolor="white", edgecolor=KLEIN, linewidth=1.2, zorder=2,
    )
    ax.add_patch(card_top)
    _draw_pill(ax, x0 + 0.5, y_top_top + 0.90,
               "Source 1  pvp.mcxssg.net/heroes  (Daily Multi-Tier Stats)", KLEIN, fontsize=7.8)

    hs_h, hs_w = hs_arr.shape[:2]
    box_w, box_h = (x1 - x0) - 0.8, (y_top_top - y_top_bot) - 0.5
    scale = min(box_w / hs_w, box_h / hs_h)
    dw, dh = hs_w * scale, hs_h * scale
    cx, cy = (x0 + x1) / 2, (y_top_bot + y_top_top) / 2
    ax.imshow(hs_arr, extent=(cx - dw / 2, cx + dw / 2, cy - dh / 2, cy + dh / 2),
              aspect="auto", zorder=3, interpolation="lanczos")

    img_x0, img_y0 = cx - dw / 2, cy - dh / 2
    # Highlight 4-tier selector bar
    tier_box = patches.Rectangle(
        (img_x0 + 0.015 * dw, img_y0 + 0.715 * dh), 0.355 * dw, 0.095 * dh,
        fill=False, edgecolor=KLEIN, linewidth=1.1, linestyle="--", zorder=5,
    )
    ax.add_patch(tier_box)
    ax.text(img_x0 + 0.385 * dw, img_y0 + 0.76 * dh, "4 Tiers (m=1,3,4,5)",
            fontsize=6.6, color=KLEIN, fontweight="bold", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.16", fc="#EEF3FF", ec=KLEIN, lw=0.6))

    # Highlight Win/Pick/Ban rate columns
    rate_box = patches.Rectangle(
        (img_x0 + 0.245 * dw, img_y0 + 0.015 * dh), 0.285 * dw, 0.35 * dh,
        fill=False, edgecolor=TEAL, linewidth=1.1, linestyle="--", zorder=5,
    )
    ax.add_patch(rate_box)

    # Bottom screenshot: pvp.qq.com official notice
    y_bot_bot, y_bot_top = 0.6, 19.3
    card_bot = patches.FancyBboxPatch(
        (x0, y_bot_bot), x1 - x0, y_bot_top - y_bot_bot,
        boxstyle="round,pad=0.18,rounding_size=0.7",
        facecolor="white", edgecolor=RED, linewidth=1.2, zorder=2,
    )
    ax.add_patch(card_bot)
    _draw_pill(ax, x0 + 0.5, y_bot_top + 0.90,
               "Source 2  pvp.qq.com  (Official Patch Notices)", RED, fontsize=7.8)

    pn_h, pn_w = pn_arr.shape[:2]
    box_w2, box_h2 = (x1 - x0) - 0.8, (y_bot_top - y_bot_bot) - 0.5
    scale2 = min(box_w2 / pn_w, box_h2 / pn_h)
    dw2, dh2 = pn_w * scale2, pn_h * scale2
    p_x0 = x0 + 0.8
    p_y0 = (y_bot_bot + y_bot_top) / 2 - dh2 / 2
    ax.imshow(pn_arr, extent=(p_x0, p_x0 + dw2, p_y0, p_y0 + dh2),
              aspect="auto", zorder=3, interpolation="lanczos")

    # Highlight hero adjustment formula line
    form_box = patches.Rectangle(
        (p_x0 + 0.015 * dw2, p_y0 + 0.010 * dh2), 0.56 * dw2, 0.102 * dh2,
        fill=False, edgecolor=RED, linewidth=1.1, linestyle="--", zorder=5,
    )
    ax.add_patch(form_box)

    # Mini callout card inside the right whitespace of Source 2 card
    mx0 = p_x0 + dw2 + 0.8
    mx1 = x1 - 0.8
    my0, my1 = y_bot_bot + 1.0, y_bot_top - 1.2
    mini_card = patches.FancyBboxPatch(
        (mx0, my0), mx1 - mx0, my1 - my0,
        boxstyle="round,pad=0.15,rounding_size=0.45",
        facecolor="#FDF8F8", edgecolor="#E6C8CD", linewidth=0.9, zorder=4,
    )
    ax.add_patch(mini_card)
    ax.text(mx0 + 0.8, my1 - 1.3, "Stage 1: Text Parsing", fontsize=7.6,
            fontweight="bold", color=RED, va="center", zorder=5)
    ax.text(mx0 + 0.8, my1 - 3.3,
            "• Extracts 5v5 hero\n  adjustment clauses\n• Resolves image &\n  multi-hero headers\n• Structured stat shift:\n  7(-0.3/Lv)→7.5(-0.3/Lv)",
            fontsize=6.9, color=INK, va="top", zorder=5, linespacing=1.42)
    ax.annotate("", xy=(p_x0 + 0.58 * dw2, p_y0 + 0.048 * dh2),
                xytext=(mx0 - 0.1, my0 + 2.0),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.9), zorder=6)

    # ------------------------------------------------------------------
    # Right column: Structured output cards (wider so text never touches borders)
    # ------------------------------------------------------------------
    rx0, rx1 = 58.6, 99.5
    rw = rx1 - rx0

    # Top-right card: Multi-Tier Daily Panel
    ty0, ty1 = 23.0, 41.2
    rc1 = patches.FancyBboxPatch(
        (rx0, ty0), rw, ty1 - ty0,
        boxstyle="round,pad=0.18,rounding_size=0.8",
        facecolor=BG_TINT, edgecolor=KLEIN, linewidth=1.1, zorder=2,
    )
    ax.add_patch(rc1)
    hdr1 = patches.FancyBboxPatch(
        (rx0, ty1 - 3.1), rw, 3.1,
        boxstyle="round,pad=0.18,rounding_size=0.6",
        facecolor=KLEIN, edgecolor="none", zorder=3,
    )
    ax.add_patch(hdr1)
    ax.text(rx0 + 1.1, ty1 - 1.55, "1. Multi-Tier Daily Hero Panel",
            fontsize=8.8, fontweight="bold", color="white", va="center", zorder=4)

    panel_lines = [
        ("Sample:", "4 tiers × 308 days × 133 heroes = 159,442 obs", INK),
        ("Outcomes:", "Demeaned win/pick ($\\widetilde{W}, \\widetilde{P}$) & raw ban ($B$)", INK),
        ("Sub-panels:", "Combat (91,920 rows) & Macro (1,232 tier-days)", DARK_GREY),
        ("Cleaning:", "Deduplicate sub-forms; flag May 1–6 gap", RED),
    ]
    yy = ty1 - 5.3
    for lbl, body, col in panel_lines:
        ax.text(rx0 + 1.0, yy, lbl, fontsize=7.8, fontweight="bold", color=KLEIN, va="top", zorder=4)
        ax.text(rx0 + 9.2, yy, body, fontsize=7.6, color=col, va="top", zorder=4)
        yy -= 3.25

    # Bottom-right card: Two-Stage Patch Table
    by0, by1 = 0.7, 19.8
    rc2 = patches.FancyBboxPatch(
        (rx0, by0), rw, by1 - by0,
        boxstyle="round,pad=0.18,rounding_size=0.8",
        facecolor=BG_TINT, edgecolor=RED, linewidth=1.1, zorder=2,
    )
    ax.add_patch(rc2)
    hdr2 = patches.FancyBboxPatch(
        (rx0, by1 - 3.1), rw, 3.1,
        boxstyle="round,pad=0.18,rounding_size=0.6",
        facecolor=RED, edgecolor="none", zorder=3,
    )
    ax.add_patch(hdr2)
    ax.text(rx0 + 1.1, by1 - 1.55, "2. Structured Patch Event Panel",
            fontsize=8.8, fontweight="bold", color="white", va="center", zorder=4)

    patch_lines = [
        ("Stage 1:", "133 patch events across 40 patch dates", INK),
        ("Scope:", "5v5 ranked heroes (97 non-season, 36 season)", DARK_GREY),
        ("Stage 2:", "56 Buff / 27 Nerf / 50 Balance (0 unclassified)", INK),
        ("Scoring:", "39/39 official match (100%); net intensity $\\rho_e$", TEAL),
    ]
    yy = by1 - 5.3
    for lbl, body, col in patch_lines:
        ax.text(rx0 + 1.0, yy, lbl, fontsize=7.8, fontweight="bold", color=RED, va="top", zorder=4)
        ax.text(rx0 + 8.6, yy, body, fontsize=7.6, color=col, va="top", zorder=4)
        yy -= 3.25

    # ------------------------------------------------------------------
    # Arrows linking sources -> structured outputs & merge
    # ------------------------------------------------------------------
    arrow_kw1 = dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", lw=1.6, color=KLEIN)
    ax.annotate("", xy=(rx0 - 0.5, 32.0), xytext=(x1 + 0.5, 32.0), arrowprops=arrow_kw1, zorder=5)
    ax.text((x1 + rx0) / 2, 33.4, "API\ncrawl", fontsize=7.0, color=KLEIN,
            ha="center", va="bottom", fontweight="bold")

    arrow_kw2 = dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", lw=1.6, color=RED)
    ax.annotate("", xy=(rx0 - 0.5, 10.2), xytext=(x1 + 0.5, 10.2), arrowprops=arrow_kw2, zorder=5)
    ax.text((x1 + rx0) / 2, 11.6, "2-stage\nparse", fontsize=7.0, color=RED,
            ha="center", va="bottom", fontweight="bold")

    # Merge arrow between bottom-right and top-right
    arrow_merge = dict(arrowstyle="-|>,head_width=0.42,head_length=0.60", lw=1.5, color=TEAL)
    ax.annotate("", xy=(75.5, ty0 - 0.4), xytext=(75.5, by1 + 0.4), arrowprops=arrow_merge, zorder=5)
    ax.text(76.7, (ty0 + by1) / 2, "Merge by hero & patch date",
            fontsize=7.3, color=TEAL, fontweight="bold", va="center", ha="left")

    out_pdf = os.path.join(OUT_DIR, "fig0a_data_sources_annotated.pdf")
    plt.savefig(out_pdf, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig0c_vector_pipeline() -> None:
    events_path = os.path.join(DATA_DIR, "patch_events.csv")

    counts_by_date: dict[str, dict[str, int]] = defaultdict(lambda: {"增强": 0, "削弱": 0, "平衡": 0})
    with open(events_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            counts_by_date[row["effective_date"]][row["direction"]] += 1

    dates_sorted = sorted(counts_by_date.keys())
    dt_list = [datetime.strptime(d, "%Y-%m-%d") for d in dates_sorted]
    buffs = np.array([counts_by_date[d]["增强"] for d in dates_sorted])
    nerfs = np.array([counts_by_date[d]["削弱"] for d in dates_sorted])
    bals = np.array([counts_by_date[d]["平衡"] for d in dates_sorted])

    fig = plt.figure(figsize=(11.6, 5.05), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.10, 1.30], hspace=0.34)

    # ------------------------------------------------------------------
    # Top Panel: Sample Timeline & Patch Cadence (308 days, 40 patch dates)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.grid(True, axis="y", color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.45)

    start_dt = datetime(2026, 1, 9)
    end_dt = datetime(2026, 11, 12)
    ax.set_xlim(start_dt - timedelta(days=4), end_dt + timedelta(days=5))

    # Season overhaul +/- 7d bands
    season_labels = [("2026-04-01", "S43 (04-01)"), ("2026-06-25", "S44 (06-25)"), ("2026-09-23", "S45 (09-23)")]
    for idx_s, (sd_str, slbl) in enumerate(season_labels):
        sd = datetime.strptime(sd_str, "%Y-%m-%d")
        ax.axvspan(sd - timedelta(days=7), sd + timedelta(days=7),
                   color=LIGHT_GREY, alpha=0.65, zorder=0,
                   label="Season ±7d" if idx_s == 0 else None)
        ax.axvline(sd, color=DARK_GREY, linestyle="--", linewidth=0.9, zorder=1)
        ax.text(sd, 18.2, slbl, fontsize=7.3, fontweight="bold", color=DARK_GREY,
                ha="center", va="bottom", zorder=5)

    # Missing low-tier window (May 1-6)
    gap_start = datetime(2026, 5, 1)
    gap_end = datetime(2026, 5, 6)
    ax.axvspan(gap_start, gap_end, color="#F4D7DC", alpha=0.85, zorder=0)
    ax.annotate("May 1–6 low-tier gap\n(m=5 intact)",
                xy=(datetime(2026, 5, 3), 11.2), xytext=(datetime(2026, 5, 16), 13.0),
                fontsize=7.0, color=RED, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.8, shrinkA=0, shrinkB=2))

    # Stacked bars
    w = 3.2
    ax.bar(dt_list, buffs, width=w, color=KLEIN, label=f"Buff ({buffs.sum()})", zorder=3)
    ax.bar(dt_list, nerfs, width=w, bottom=buffs, color=RED, label=f"Nerf ({nerfs.sum()})", zorder=3)
    ax.bar(dt_list, bals, width=w, bottom=buffs + nerfs, color=TEAL, label=f"Balance ({bals.sum()})", zorder=3)

    ax.set_ylim(0, 21.0)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel("# Heroes / Patch", fontsize=8.2)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(axis="both", labelsize=7.8)

    ax.set_title(
        "A. Sample Window & Formal Patch Cadence (2026-01-09 to 2026-11-12: 308 Days, 40 Patch Dates, 133 Events)",
        loc="left", fontsize=9.2, fontweight="bold", color=INK, pad=10,
    )
    # 2x2 legend in upper-left over Jan-Feb (max bar height = 5, ends cleanly before S43)
    ax.legend(loc="upper left", ncol=2, fontsize=7.3, handlelength=1.3, columnspacing=0.9,
              bbox_to_anchor=(0.0, 0.99))

    # ------------------------------------------------------------------
    # Bottom Panel: Worked Examples of Two-Stage Parser (Real CSV Events)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 27.0)
    ax2.axis("off")

    ax2.text(0.0, 25.8,
             "B. Two-Stage Formal-Server Patch Parser: Worked Examples from patch_events.csv",
             fontsize=9.2, fontweight="bold", color=INK, va="center")

    col_x = [0.5, 13.0, 48.0, 77.5]
    col_w = [11.8, 34.0, 28.5, 21.8]
    hdr_labels = [
        "Hero (Date)",
        "Stage 1: Cleaned Official Text",
        "Stage 2: Curve & Benchmark Eval",
        "Output: Class & $\\Delta_{\\mathrm{rel}}$",
    ]
    for cx, cw, hl in zip(col_x, col_w, hdr_labels):
        rect = patches.FancyBboxPatch(
            (cx, 20.6), cw, 3.0,
            boxstyle="round,pad=0.12,rounding_size=0.35",
            facecolor="#2B313B", edgecolor="none", zorder=2,
        )
        ax2.add_patch(rect)
        ax2.text(cx + cw / 2, 22.1, hl, fontsize=7.6, fontweight="bold",
                 color="white", ha="center", va="center", zorder=3)

    examples = [
        {
            "hero": "Jiang Ziya\n2026-07-30",
            "raw": "Skill 2 Cooldown:\n11(-0.6/Lv) -> 10(-0.4/Lv)",
            "eval": "Skill curve Lv.1 (11→10s, ↑)\n& Lv.6 (8→8s, 0); n_up=1, n_down=0",
            "out_lbl": "Buff",
            "out_val": "$\\Delta_{\\mathrm{rel}} = +5.3\\%$",
            "color": KLEIN,
        },
        {
            "hero": "Xinmo Liu'er\n2026-08-27",
            "raw": "Skill 2 Base Damage:\n180(+36/Lv)(+1.25Ad) -> 170(+34/Lv)(+1.15Ad)",
            "eval": "Benchmark AD=500: Lv.1 (805→745)\n& Lv.6 (985→915); n_up=0, n_down=1",
            "out_lbl": "Nerf",
            "out_val": "$\\Delta_{\\mathrm{rel}} = -7.3\\%$",
            "color": RED,
        },
        {
            "hero": "Zhuge Liang\n2026-03-12",
            "raw": "Skill 1 Base Damage:\n500(+100/Lv)(+0.7Ap) -> 450(+90/Lv)(+0.8Ap)",
            "eval": "Benchmark AP=800: base ↓ vs. Ap ↑\ntrade-off (n_up=1, n_down=1)",
            "out_lbl": "Balance",
            "out_val": "$\\Delta_{\\mathrm{rel}} = +0.4\\%$",
            "color": TEAL,
        },
    ]

    row_tops = [19.4, 12.9, 6.4]
    row_h = 5.4
    for rtop, ex in zip(row_tops, examples):
        ybot = rtop - row_h
        ymid = ybot + row_h / 2

        row_bg = patches.FancyBboxPatch(
            (0.5, ybot), 98.8, row_h,
            boxstyle="round,pad=0.10,rounding_size=0.4",
            facecolor=BG_TINT, edgecolor="#DCD6CE", linewidth=0.8, zorder=1,
        )
        ax2.add_patch(row_bg)

        bar = patches.Rectangle((0.5, ybot), 0.7, row_h, facecolor=ex["color"], edgecolor="none", zorder=2)
        ax2.add_patch(bar)

        ax2.text(col_x[0] + 1.4, ymid, ex["hero"], fontsize=7.6, fontweight="bold",
                 color=INK, va="center", ha="left", zorder=3)

        ax2.text(col_x[1] + 0.6, ymid, ex["raw"], fontsize=7.2, color=INK,
                 va="center", ha="left", zorder=3, linespacing=1.35)

        ax2.annotate("", xy=(col_x[2] - 0.3, ymid), xytext=(col_x[1] + col_w[1] + 0.1, ymid),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45",
                                     color=DARK_GREY, lw=1.0), zorder=4)

        ax2.text(col_x[2] + 0.5, ymid, ex["eval"], fontsize=7.2, color=DARK_GREY,
                 va="center", ha="left", zorder=3, linespacing=1.35)

        ax2.annotate("", xy=(col_x[3] - 0.3, ymid), xytext=(col_x[2] + col_w[2] + 0.1, ymid),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45",
                                     color=DARK_GREY, lw=1.0), zorder=4)

        pill_x = col_x[3] + 1.0
        ax2.text(pill_x, ymid + 0.95, ex["out_lbl"], fontsize=7.5, fontweight="bold",
                 color="white", va="center", ha="left", zorder=4,
                 bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.35",
                           facecolor=ex["color"], edgecolor="none"))
        ax2.text(pill_x, ymid - 1.35, ex["out_val"], fontsize=7.5, fontweight="bold",
                 color=ex["color"], va="center", ha="left", zorder=4)

    out_pdf = os.path.join(OUT_DIR, "fig0c_data_pipeline_vector.pdf")
    plt.savefig(out_pdf, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main() -> None:
    configure_style()
    hs_path = os.path.join(RAW_DIR, "src_herostats.png")
    pn_path = os.path.join(RAW_DIR, "src_patchnote.png")
    if os.path.exists(hs_path) and os.path.exists(pn_path):
        make_fig0a_annotated_sources()
    else:
        print(
            "Skipping fig0a_data_sources_annotated.pdf: local webpage screenshots "
            f"not found in {RAW_DIR} (excluded from public repo)."
        )
    make_fig0c_vector_pipeline()


if __name__ == "__main__":
    main()
