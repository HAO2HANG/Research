#!/usr/bin/env python3
"""Run the full econometric estimation suite on the Honor of Kings formal-server panel (datas/panel/).

All specifications are estimated via pandas / numpy / statsmodels.api.OLS with robust/clustered SEs:
  - Table 0 (Baseline): Pre-patch [-7,-1] win/pick baselines for non-season patches (N=97)
  - Table 1 (RQ2 Tier Shift): Short-run [1,7] and long-run [15,28] net effects across 4 tiers (hero-clustered SE)
  - Table 2 (RQ1 Stacked ES): Daily stacked event study with event FEs (truncated at next patch, hero-clustered SE)
  - Table 2b (RQ1 Dose-Response): Week-1 continuous intensity (net_rel) OLS + 2x2 covariance matrix
  - Table 3 (RQ2 DDD): Top-1000 Apex (m=5) vs. All Tiers (m=1) cross-tier DDD (hero-clustered SE)
  - Table 3b (RQ1/2 Mediation): Top-1000 combat mechanisms (KDA / MVP rate / medal rate / dmg/min% / gold/min%)
  - Table 4 (RQ3 Peer Spillover): Saturated OLS on untreated within-role peers (event-clustered SE)
  - Table 5 (RQ3 Macro Balance): Regular weekly (N=37) vs. seasonal (N=3) macro balance OLS (HC1 SE)

Outputs:
  - datas/panel/econometric_results.txt
  - datas/panel/econometric_results.json

Usage:
    python3 datas/run_econometrics.py
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

MODE_NAMES = {1: "All Tiers", 3: "1350+", 4: "Top Ranked", 5: "Top-1000 Apex"}
DIRECTIONS = ["增强", "削弱", "平衡"]
DIR_EN = {"增强": "Buff", "削弱": "Nerf", "平衡": "Balance"}
ES_BINS = [
    ("[-14,-8]", -14, -8),
    ("[0,3]", 0, 3),
    ("[4,7]", 4, 7),
    ("[8,14]", 8, 14),
    ("[15,28]", 15, 28),
]


def stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def _fit_intercept_clustered(df: pd.DataFrame, col: str, cluster_col: str) -> dict[str, Any]:
    """Fit y = const + u via statsmodels OLS with cluster-robust SE."""
    sub = df.dropna(subset=[col])
    n = len(sub)
    if n < 2:
        return {
            "coef": float("nan"), "se": float("nan"), "t": float("nan"),
            "p": 1.0, "stars": "", "n": int(n), "clusters": int(sub[cluster_col].nunique()),
        }
    g = int(sub[cluster_col].nunique())
    X = np.ones((n, 1), dtype=float)
    if g > 1:
        fit = sm.OLS(sub[col].to_numpy(dtype=float), X).fit(
            cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()}
        )
    else:
        fit = sm.OLS(sub[col].to_numpy(dtype=float), X).fit(cov_type="HC1")
    coef = float(fit.params[0])
    se = float(fit.bse[0])
    t_val = float(fit.tvalues[0])
    p_val = float(fit.pvalues[0])
    return {
        "coef": coef,
        "se": se,
        "t": t_val,
        "p": p_val,
        "stars": stars(p_val),
        "n": int(n),
        "clusters": g,
    }


def _extract_param(fit, name: str, n: int, g: int) -> dict[str, Any]:
    coef = float(fit.params[name])
    se = float(fit.bse[name])
    t_val = float(fit.tvalues[name])
    p_val = float(fit.pvalues[name])
    return {
        "coef": coef,
        "se": se,
        "t": t_val,
        "p": p_val,
        "stars": stars(p_val),
        "n": int(n),
        "clusters": int(g),
    }


def load_all(datadir: str = "datas") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict, dict, dict, dict]:
    pe = pd.read_csv(os.path.join(datadir, "patch_events.csv"), encoding="utf-8-sig")
    if "is_test_server" in pe.columns:
        pe = pe[pe["is_test_server"].fillna(0).astype(int) == 0].copy()
    pe["hero"] = pe["hero"].astype(str).str.strip()
    pe["effective_date"] = pe["effective_date"].astype(str).str.strip()
    pe["direction"] = pe["direction"].astype(str).str.strip()
    pe["is_season"] = pe["is_season"].astype(int)

    hd = pd.read_csv(os.path.join(datadir, "panel", "hero_day.csv.gz"))
    hd["hero"] = hd["hero"].astype(str).str.strip()
    hd["date"] = hd["date"].astype(str).str.strip()
    hd["mode"] = hd["mode"].astype(int)
    hd["role0"] = hd["role"].fillna("").astype(str).str.split("/").str[0]

    # Build fast nested dict lookup: panel_map[(m, hero, date)] -> row dict
    panel_map: dict[tuple[int, str, str], dict[str, float]] = {}
    role_map: dict[str, str] = {}
    heroes_by_role: dict[str, set[str]] = defaultdict(set)
    for row in hd[["mode", "hero", "date", "role0", "win", "pick", "ban", "bp", "dev_win_day", "dev_pick_day", "is_new"]].itertuples(index=False):
        m, h, d, r, win, pick, ban, bp, dwin, dpick, is_new = row
        role_map[h] = r
        heroes_by_role[r].add(h)
        panel_map[(m, h, d)] = {
            "win": float(win) if pd.notna(win) else float("nan"),
            "pick": float(pick) if pd.notna(pick) else float("nan"),
            "ban": float(ban) if pd.notna(ban) else 0.0,
            "bp": float(bp) if pd.notna(bp) else float("nan"),
            "dev_win": float(dwin) if pd.notna(dwin) else float("nan"),
            "dev_pick": float(dpick) if pd.notna(dpick) else float("nan"),
            "is_new": int(is_new) if pd.notna(is_new) else 0,
        }

    bi = pd.read_csv(os.path.join(datadir, "panel", "balance_index.csv"), encoding="utf-8-sig")
    bi = bi[bi["pick_sum_ok"] == 1].copy()
    bi["mode"] = bi["mode"].astype(int)
    bi["date"] = bi["date"].astype(str).str.strip()
    bidx_map: dict[tuple[int, str], dict[str, float]] = {}
    for row in bi[["mode", "date", "pick_p90_p10", "pick_p75_p25", "pick_hhi", "pick_eff_n", "pick_top1", "pick_top5", "win_sd", "win_weighted_sd"]].itertuples(index=False):
        m, d, p90, p75, hhi, eff_n, top1, top5, wsd, wwsd = row
        bidx_map[(m, d)] = {
            "p90_p10": float(p90),
            "p75_p25": float(p75),
            "hhi": float(hhi),
            "eff_n": float(eff_n),
            "top1": float(top1) * 100.0,
            "top5": float(top5) * 100.0,
            "win_sd": float(wsd),
            "win_w_sd": float(wwsd),
        }

    # Mode 5 combat mechanism panel from raw csv
    mech_map: dict[tuple[str, str], dict[str, float]] = {}
    for path in sorted(glob.glob(os.path.join(datadir, "csv", "heroes_*_5.csv"))):
        day = os.path.basename(path).split("_")[1]
        d_str = f"{day[:4]}-{day[4:6]}-{day[6:8]}"
        df_c = pd.read_csv(path, encoding="utf-8-sig")
        for _, r in df_c.iterrows():
            h = str(r.get("英雄") or "").strip()
            if not h:
                continue
            mech_map[(h, d_str)] = {
                "kda": float(pd.to_numeric(r.get("KDA"), errors="coerce")),
                "mvp": float(pd.to_numeric(r.get("MVP率"), errors="coerce")),
                "medal": float(pd.to_numeric(r.get("拿牌率"), errors="coerce")),
                "dmg_pm": float(pd.to_numeric(r.get("分均输出"), errors="coerce")),
                "gold_pm": float(pd.to_numeric(r.get("分均经济"), errors="coerce")),
            }

    # Next formal patch date by hero (across ALL formal events for truncation)
    dates_by_hero: dict[str, list[date]] = defaultdict(list)
    for row in pe[["hero", "effective_date"]].itertuples(index=False):
        dt = date.fromisoformat(row.effective_date)
        if dt not in dates_by_hero[row.hero]:
            dates_by_hero[row.hero].append(dt)
    for h in dates_by_hero:
        dates_by_hero[h].sort()

    new_days_set = set(hd[hd["is_new"] == 1]["date"].unique())
    return pe, hd, bi, panel_map, role_map, heroes_by_role, bidx_map, mech_map, dates_by_hero, new_days_set


def max_post_k(hero: str, dt0: date, dates_by_hero: dict[str, list[date]], cap: int = 28) -> int:
    """Truncate post-event window strictly before hero's next formal patch."""
    nxt = [d for d in dates_by_hero[hero] if d > dt0]
    if not nxt:
        return cap
    return min(cap, (nxt[0] - dt0).days - 1)


def window_mean(panel_map: dict, m: int, hero: str, dt0: date, k_start: int, k_end: int, col: str) -> float:
    vals = []
    for k in range(k_start, k_end + 1):
        rec = panel_map.get((m, hero, (dt0 + timedelta(days=k)).isoformat()))
        if rec is not None and not np.isnan(rec[col]):
            vals.append(rec[col])
    return float(np.mean(vals)) if vals else float("nan")


def compute_baselines_and_tier_shifts(
    ns_events: pd.DataFrame, panel_map: dict, dates_by_hero: dict
) -> tuple[dict, dict]:
    """Table 0 ([-7,-1] pre-patch baselines) and Table 1 (RQ2 multi-tier short & long shifts)."""
    baselines: dict[str, dict[str, dict]] = {}
    tier_shifts: dict[str, dict[str, dict]] = {}

    for m in [1, 3, 4, 5]:
        m_key = str(m)
        baselines[m_key] = {}
        tier_shifts[m_key] = {}
        for d_type in DIRECTIONS:
            sub = ns_events[ns_events["direction"] == d_type]
            pre_w, pre_p, pre_b = [], [], []
            rows_shift = []
            for _, e in sub.iterrows():
                h = e["hero"]
                dt0 = date.fromisoformat(e["effective_date"])
                mk = max_post_k(h, dt0, dates_by_hero, 28)

                bw_raw = window_mean(panel_map, m, h, dt0, -7, -1, "win")
                bp_raw = window_mean(panel_map, m, h, dt0, -7, -1, "pick")
                bb_raw = window_mean(panel_map, m, h, dt0, -7, -1, "ban")
                if not np.isnan(bw_raw):
                    pre_w.append(bw_raw)
                if not np.isnan(bp_raw):
                    pre_p.append(bp_raw)
                if not np.isnan(bb_raw):
                    pre_b.append(bb_raw)

                bw = window_mean(panel_map, m, h, dt0, -7, -1, "dev_win")
                bp = window_mean(panel_map, m, h, dt0, -7, -1, "dev_pick")
                bb = bb_raw

                short_end = min(7, mk)
                sw = window_mean(panel_map, m, h, dt0, 1, short_end, "dev_win") if short_end >= 1 else float("nan")
                sp = window_mean(panel_map, m, h, dt0, 1, short_end, "dev_pick") if short_end >= 1 else float("nan")
                sb = window_mean(panel_map, m, h, dt0, 1, short_end, "ban") if short_end >= 1 else float("nan")

                lw = window_mean(panel_map, m, h, dt0, 15, mk, "dev_win") if mk >= 15 else float("nan")
                lp = window_mean(panel_map, m, h, dt0, 15, mk, "dev_pick") if mk >= 15 else float("nan")
                lb = window_mean(panel_map, m, h, dt0, 15, mk, "ban") if mk >= 15 else float("nan")

                rows_shift.append({
                    "hero": h,
                    "dw_s": sw - bw if (not np.isnan(sw) and not np.isnan(bw)) else float("nan"),
                    "dw_l": lw - bw if (not np.isnan(lw) and not np.isnan(bw)) else float("nan"),
                    "dp_s": sp - bp if (not np.isnan(sp) and not np.isnan(bp)) else float("nan"),
                    "dp_l": lp - bp if (not np.isnan(lp) and not np.isnan(bp)) else float("nan"),
                    "db_s": sb - bb if (not np.isnan(sb) and not np.isnan(bb)) else float("nan"),
                    "db_l": lb - bb if (not np.isnan(lb) and not np.isnan(bb)) else float("nan"),
                })

            df_s = pd.DataFrame(rows_shift)
            baselines[m_key][d_type] = {
                "n_events": int(len(sub)),
                "win": float(np.mean(pre_w)) if pre_w else float("nan"),
                "pick": float(np.mean(pre_p)) if pre_p else float("nan"),
                "ban": float(np.mean(pre_b)) if pre_b else float("nan"),
            }
            tier_shifts[m_key][d_type] = {
                "n_events": int(len(sub)),
                "dev_win_[1,7]": _fit_intercept_clustered(df_s, "dw_s", "hero"),
                "dev_win_[15,28]": _fit_intercept_clustered(df_s, "dw_l", "hero"),
                "dev_pick_[1,7]": _fit_intercept_clustered(df_s, "dp_s", "hero"),
                "dev_pick_[15,28]": _fit_intercept_clustered(df_s, "dp_l", "hero"),
                "ban_[1,7]": _fit_intercept_clustered(df_s, "db_s", "hero"),
                "ban_[15,28]": _fit_intercept_clustered(df_s, "db_l", "hero"),
            }
    return baselines, tier_shifts


def compute_rq1_event_study(
    ns_events: pd.DataFrame, panel_map: dict, dates_by_hero: dict
) -> dict:
    """Table 2 (RQ1): Daily stacked panel OLS with event FE and hero-clustered SE, truncated on re-patch."""
    results: dict[str, dict] = {}
    bin_names = [b[0] for b in ES_BINS]

    for m in [1, 5]:
        m_key = str(m)
        results[m_key] = {}
        for d_type in DIRECTIONS:
            sub = ns_events[ns_events["direction"] == d_type]
            results[m_key][d_type] = {}
            for metric in ["dev_win", "dev_pick", "ban"]:
                rows = []
                for ev_i, (_, e) in enumerate(sub.iterrows()):
                    h = e["hero"]
                    dt0 = date.fromisoformat(e["effective_date"])
                    mk = max_post_k(h, dt0, dates_by_hero, 28)
                    ev_rows = []
                    has_base = False
                    for k in range(-14, mk + 1):
                        rec = panel_map.get((m, h, (dt0 + timedelta(days=k)).isoformat()))
                        if rec is not None and not np.isnan(rec[metric]):
                            if -7 <= k <= -1:
                                has_base = True
                            ev_rows.append({"ev": ev_i, "hero": h, "k": k, "y": rec[metric]})
                    if has_base:
                        rows.extend(ev_rows)
                df = pd.DataFrame(rows)
                for bname, lo, hi in ES_BINS:
                    df[bname] = ((df["k"] >= lo) & (df["k"] <= hi)).astype(float)
                fe_dummies = pd.get_dummies(df["ev"], prefix="ev", drop_first=False, dtype=float)
                X = pd.concat([df[bin_names], fe_dummies], axis=1)
                fit = sm.OLS(df["y"].to_numpy(dtype=float), X).fit(
                    cov_type="cluster", cov_kwds={"groups": df["hero"].to_numpy()}
                )
                n_obs = len(df)
                n_clust = int(df["hero"].nunique())
                n_ev = int(df["ev"].nunique())
                bins_out = {bname: _extract_param(fit, bname, n_obs, n_clust) for bname in bin_names}
                results[m_key][d_type][metric] = {
                    "n_obs": int(n_obs),
                    "n_events": n_ev,
                    "n_clusters": n_clust,
                    "bins": bins_out,
                }
    return results


def compute_rq1_dose_response(
    ns_events: pd.DataFrame, panel_map: dict, dates_by_hero: dict
) -> dict:
    """Table 2b (RQ1): Continuous Dose-Response OLS ΔY_[1,7] = γ0 + γ1 * ρ_e + u."""
    results: dict[str, dict] = {}
    for m in [1, 5]:
        m_key = str(m)
        results[m_key] = {}
        for metric in ["dev_win", "dev_pick", "ban"]:
            rows = []
            for _, e in ns_events.iterrows():
                if pd.isna(e["net_rel"]):
                    continue
                nr = float(e["net_rel"])
                h = e["hero"]
                dt0 = date.fromisoformat(e["effective_date"])
                mk = max_post_k(h, dt0, dates_by_hero, 28)
                short_end = min(7, mk)
                if short_end < 1:
                    continue
                b_val = window_mean(panel_map, m, h, dt0, -7, -1, metric)
                s_val = window_mean(panel_map, m, h, dt0, 1, short_end, metric)
                if not np.isnan(b_val) and not np.isnan(s_val):
                    rows.append({
                        "hero": h,
                        "date": e["effective_date"],
                        "x": nr,
                        "y": s_val - b_val,
                    })
            df = pd.DataFrame(rows)
            X = sm.add_constant(df["x"].to_numpy(dtype=float))
            fit = sm.OLS(df["y"].to_numpy(dtype=float), X).fit(
                cov_type="cluster", cov_kwds={"groups": df["hero"].to_numpy()}
            )
            cov_m = fit.cov_params()
            p_slope = float(fit.pvalues[1])
            results[m_key][metric] = {
                "intercept": float(fit.params[0]),
                "beta": float(fit.params[1]),
                "se": float(fit.bse[1]),
                "t": float(fit.tvalues[1]),
                "p": p_slope,
                "stars": stars(p_slope),
                "r2": float(fit.rsquared),
                "n": int(len(df)),
                "clusters": int(df["hero"].nunique()),
                "cov_matrix": [[float(cov_m[0, 0]), float(cov_m[0, 1])], [float(cov_m[1, 0]), float(cov_m[1, 1])]],
                "points": df[["hero", "date", "x", "y"]].to_dict(orient="records"),
            }
    return results


def compute_rq2_ddd(
    ns_events: pd.DataFrame, panel_map: dict, dates_by_hero: dict
) -> dict:
    """Table 3 (RQ2): Cross-tier Triple Differences (Mode 5 - Mode 1) with truncation."""
    results: dict[str, dict] = {}
    for d_type in DIRECTIONS:
        sub = ns_events[ns_events["direction"] == d_type]
        results[d_type] = {}
        for wname, k_lo, k_hi in [("[1,7]", 1, 7), ("[15,28]", 15, 28)]:
            rows = []
            for _, e in sub.iterrows():
                h = e["hero"]
                dt0 = date.fromisoformat(e["effective_date"])
                mk = max_post_k(h, dt0, dates_by_hero, 28)
                hi = min(k_hi, mk)
                if hi < k_lo:
                    continue
                rec: dict[str, Any] = {"hero": h}
                for metric in ["dev_win", "dev_pick", "ban"]:
                    b1 = window_mean(panel_map, 1, h, dt0, -7, -1, metric)
                    w1 = window_mean(panel_map, 1, h, dt0, k_lo, hi, metric)
                    b5 = window_mean(panel_map, 5, h, dt0, -7, -1, metric)
                    w5 = window_mean(panel_map, 5, h, dt0, k_lo, hi, metric)
                    if not any(np.isnan(v) for v in (b1, w1, b5, w5)):
                        rec[metric] = (w5 - b5) - (w1 - b1)
                    else:
                        rec[metric] = float("nan")
                rows.append(rec)
            df = pd.DataFrame(rows)
            results[d_type][wname] = {
                metric: _fit_intercept_clustered(df, metric, "hero")
                for metric in ["dev_win", "dev_pick", "ban"]
            }
    return results


def compute_mode5_mediation(
    ns_events: pd.DataFrame, mech_map: dict, dates_by_hero: dict
) -> dict:
    """Table 3b: Mode 5 Combat Mediation ([1,7] vs [-7,-1], truncated on re-patch, hero-clustered SE)."""
    specs = [
        ("kda", False),
        ("mvp", False),
        ("medal", False),
        ("dmg_pm", True),
        ("gold_pm", True),
    ]
    results: dict[str, dict] = {}
    for d_type in DIRECTIONS:
        sub = ns_events[ns_events["direction"] == d_type]
        rows = []
        for _, e in sub.iterrows():
            h = e["hero"]
            dt0 = date.fromisoformat(e["effective_date"])
            mk = max_post_k(h, dt0, dates_by_hero, 28)
            hi = min(7, mk)
            if hi < 1:
                continue
            pre_recs = [mech_map[(h, (dt0 + timedelta(days=k)).isoformat())] for k in range(-7, 0) if (h, (dt0 + timedelta(days=k)).isoformat()) in mech_map]
            post_recs = [mech_map[(h, (dt0 + timedelta(days=k)).isoformat())] for k in range(1, hi + 1) if (h, (dt0 + timedelta(days=k)).isoformat()) in mech_map]
            rec: dict[str, Any] = {"hero": h}
            for col, is_pct in specs:
                pre_v = [r[col] for r in pre_recs if not np.isnan(r[col])]
                post_v = [r[col] for r in post_recs if not np.isnan(r[col])]
                if pre_v and post_v:
                    m_pre = float(np.mean(pre_v))
                    m_post = float(np.mean(post_v))
                    rec[col] = ((m_post - m_pre) / m_pre * 100.0) if is_pct else (m_post - m_pre)
                else:
                    rec[col] = float("nan")
            rows.append(rec)
        df = pd.DataFrame(rows)
        results[d_type] = {
            col: _fit_intercept_clustered(df, col, "hero")
            for col, _ in specs
        }
    return results


def compute_rq3_peer_spillover(
    all_events: pd.DataFrame, ns_events: pd.DataFrame, panel_map: dict, role_map: dict, heroes_by_role: dict
) -> dict:
    """Table 4 (RQ3): Within-role untreated peer spillover saturated OLS (event-clustered SE)."""
    patch_by_date: dict[str, set[str]] = defaultdict(set)
    for row in all_events[["effective_date", "hero"]].itertuples(index=False):
        patch_by_date[row.effective_date].add(row.hero)

    results: dict[str, dict] = {}
    groups = ["Top3", "Mid", "Cold"]
    for m in [1, 5]:
        m_key = str(m)
        results[m_key] = {}
        for d_type in ["削弱", "增强"]:
            sub = ns_events[ns_events["direction"] == d_type]
            rows = []
            for _, e in sub.iterrows():
                h = e["hero"]
                r = role_map.get(h, "")
                dt0 = date.fromisoformat(e["effective_date"])
                ev_key = f"{e['effective_date']}_{h}"
                treated_in_win: set[str] = set()
                for k in range(-7, 8):
                    treated_in_win |= patch_by_date.get((dt0 + timedelta(days=k)).isoformat(), set())
                peers = [p for p in sorted(heroes_by_role.get(r, set())) if p != h and p not in treated_in_win]

                peer_list = []
                for p in peers:
                    pre_p = window_mean(panel_map, m, p, dt0, -7, -1, "pick")
                    post_p = window_mean(panel_map, m, p, dt0, 1, 7, "pick")
                    if np.isnan(pre_p) or np.isnan(post_p):
                        continue
                    pre_dw = window_mean(panel_map, m, p, dt0, -7, -1, "dev_win")
                    post_dw = window_mean(panel_map, m, p, dt0, 1, 7, "dev_win")
                    pre_w = window_mean(panel_map, m, p, dt0, -7, -1, "win")
                    post_w = window_mean(panel_map, m, p, dt0, 1, 7, "win")
                    peer_list.append((
                        pre_p,
                        p,
                        post_p - pre_p,
                        post_dw - pre_dw if (not np.isnan(pre_dw) and not np.isnan(post_dw)) else float("nan"),
                        post_w - pre_w if (not np.isnan(pre_w) and not np.isnan(post_w)) else float("nan"),
                    ))
                peer_list.sort(key=lambda x: (-x[0], x[1]))
                for idx, (_, p, dp, ddw, dw) in enumerate(peer_list):
                    grp = "Top3" if idx < 3 else ("Mid" if idx < 10 else "Cold")
                    rows.append({
                        "ev_key": ev_key,
                        "group": grp,
                        "pick": dp,
                        "dev_win": ddw,
                        "win": dw,
                    })

            df = pd.DataFrame(rows)
            results[m_key][d_type] = {}
            for ycol in ["pick", "dev_win", "win"]:
                sub_df = df.dropna(subset=[ycol])
                X = pd.get_dummies(sub_df["group"], dtype=float)
                for g in groups:
                    if g not in X.columns:
                        X[g] = 0.0
                X = X[groups]
                fit = sm.OLS(sub_df[ycol].to_numpy(dtype=float), X).fit(
                    cov_type="cluster", cov_kwds={"groups": sub_df["ev_key"].to_numpy()}
                )
                n_clust = int(sub_df["ev_key"].nunique())
                grp_out = {}
                for g in groups:
                    n_g = int((sub_df["group"] == g).sum())
                    grp_out[g] = _extract_param(fit, g, n_g, n_clust)
                results[m_key][d_type][ycol] = grp_out
    return results


def compute_rq3_macro_balance(
    all_events: pd.DataFrame, bidx_map: dict, new_days_set: set[str]
) -> dict:
    """Table 5 (RQ3): Macro balance index regressions (Baseline + NewHeroWindow robustness, HC1 SE)."""
    season_dates = set(all_events[all_events["is_season"] == 1]["effective_date"].unique())
    all_patch_dates = sorted(all_events["effective_date"].unique())
    metrics = ["p90_p10", "eff_n", "top5", "win_w_sd"]

    out: dict[str, dict] = {"baseline": {}, "with_new_hero_control": {}}
    for m in [1, 5]:
        m_key = str(m)
        rows = []
        for d_str in all_patch_dates:
            dt0 = date.fromisoformat(d_str)
            pre = [bidx_map[(m, (dt0 + timedelta(days=k)).isoformat())] for k in range(-7, 0) if (m, (dt0 + timedelta(days=k)).isoformat()) in bidx_map]
            post = [bidx_map[(m, (dt0 + timedelta(days=k)).isoformat())] for k in range(1, 8) if (m, (dt0 + timedelta(days=k)).isoformat()) in bidx_map]
            if not pre or not post:
                continue
            is_sea = 1.0 if d_str in season_dates else 0.0
            is_reg = 1.0 - is_sea
            new_win = 1.0 if any((dt0 + timedelta(days=k)).isoformat() in new_days_set for k in range(0, 8)) else 0.0
            rec: dict[str, Any] = {
                "date": d_str,
                "reg": is_reg,
                "sea": is_sea,
                "new_win": new_win,
            }
            for met in metrics:
                rec[met] = float(np.mean([x[met] for x in post]) - np.mean([x[met] for x in pre]))
            rows.append(rec)

        df = pd.DataFrame(rows)
        n_reg = int(df["reg"].sum())
        n_sea = int(df["sea"].sum())
        n_new = int(df["new_win"].sum())
        out["baseline"][m_key] = {"n_total": int(len(df)), "n_reg": n_reg, "n_sea": n_sea, "metrics": {}}
        out["with_new_hero_control"][m_key] = {"n_total": int(len(df)), "n_reg": n_reg, "n_sea": n_sea, "n_new_win": n_new, "metrics": {}}

        for met in metrics:
            y = df[met].to_numpy(dtype=float)
            f_base = sm.OLS(y, df[["reg", "sea"]]).fit(cov_type="HC1")
            out["baseline"][m_key]["metrics"][met] = {
                "reg": _extract_param(f_base, "reg", n_reg, n_reg),
                "sea": _extract_param(f_base, "sea", n_sea, n_sea),
                "r2": float(f_base.rsquared),
            }
            f_ctrl = sm.OLS(y, df[["reg", "sea", "new_win"]]).fit(cov_type="HC1")
            out["with_new_hero_control"][m_key]["metrics"][met] = {
                "reg": _extract_param(f_ctrl, "reg", n_reg, n_reg),
                "sea": _extract_param(f_ctrl, "sea", n_sea, n_sea),
                "new_win": _extract_param(f_ctrl, "new_win", n_new, n_new),
                "r2": float(f_ctrl.rsquared),
            }
    return out


def format_report(res: dict) -> str:
    lines: list[str] = []
    add = lines.append

    add("=" * 96)
    add("Table 1 (Table 0 + RQ2): Non-Season Patch Events (N=97) Pre-Patch [-7,-1] Baselines & [1,7] / [15,28] Net Effects (Truncated, Hero-Clustered SE)")
    add("=" * 96)
    for m in [1, 3, 4, 5]:
        mk = str(m)
        add(f"\n--- Tier {m}: {MODE_NAMES[m]} ---")
        add(f"{'Dir':7s} | {'N':>3s} | {'Pre Win':>8s} | {'Pre Pick':>8s} | {'SR Δdev_win[1,7]':>18s} | {'LR Δdev_win[15,28]':>19s} | {'SR Δdev_pick[1,7]':>18s} | {'LR Δdev_pick[15,28]':>19s} | {'LR Δban[15,28]':>16s}")
        for d_type in DIRECTIONS:
            b = res["baselines"][mk][d_type]
            s = res["rq2_tier_shift"][mk][d_type]
            ws, wl = s["dev_win_[1,7]"], s["dev_win_[15,28]"]
            ps, pl = s["dev_pick_[1,7]"], s["dev_pick_[15,28]"]
            bl = s["ban_[15,28]"]
            add(
                f"{DIR_EN[d_type]:7s} | {b['n_events']:3d} | {b['win']:7.2f}% | {b['pick']:7.2f}% | "
                f"{ws['coef']:+6.2f}{ws['stars']:3s} ({ws['se']:.2f}) | "
                f"{wl['coef']:+6.2f}{wl['stars']:3s} ({wl['se']:.2f}) | "
                f"{ps['coef']:+6.2f}{ps['stars']:3s} ({ps['se']:.2f}) | "
                f"{pl['coef']:+6.2f}{pl['stars']:3s} ({pl['se']:.2f}) | "
                f"{bl['coef']:+6.2f}{bl['stars']:3s} ({bl['se']:.2f})"
            )

    add("\n" + "=" * 96)
    add("Table 2 (RQ1): Stacked Event-Study Daily Panel OLS with Event FEs (Baseline [-7,-1]=0, Truncated, Hero-Clustered SE)")
    add("=" * 96)
    m_labels = [("dev_win", "Win Dev Δdev_win"), ("dev_pick", "Pick Dev Δdev_pick"), ("ban", "Ban Rate Δban")]
    for m in [1, 5]:
        mk = str(m)
        add(f"\n--- Tier {m}: {MODE_NAMES[m]} ---")
        for d_type in DIRECTIONS:
            for metric, m_label in m_labels:
                cell_info = res["rq1_event_study"][mk][d_type][metric]
                bins = cell_info["bins"]
                cells = [f"{bname}: {bins[bname]['coef']:+.2f}{bins[bname]['stars']:3s}({bins[bname]['se']:.2f})" for bname, _, _ in ES_BINS]
                add(f"  {DIR_EN[d_type]:7s} | {m_label:18s} (obs={cell_info['n_obs']:4d}) | " + " | ".join(cells))

    add("\n--- RQ1 Supplement: Continuous Dose-Response OLS (ΔY_[1,7] = γ0 + γ1 * ρ_e + u, Truncated + Hero-Clustered SE) ---")
    for m in [1, 5]:
        mk = str(m)
        for metric, m_label in [("dev_win", "Δdev_win[1,7]"), ("dev_pick", "Δdev_pick[1,7]"), ("ban", "Δban[1,7]")]:
            r = res["rq1_dose_response"][mk][metric]
            add(f"  Mode {m} ({MODE_NAMES[m]}) | {m_label:15s}: β = {r['beta']:+.3f}{r['stars']:3s} (SE={r['se']:.3f}, t={r['t']:+.2f}, p={r['p']:.4f}, R2={r['r2']:.3f}, N={r['n']})")

    add("\n" + "=" * 96)
    add("Table 3 (RQ2): Cross-Tier Heterogeneity DDD (Mode 5 Top-1000 Apex vs. Mode 1 All Tiers, Truncated + Hero-Clustered SE)")
    add("=" * 96)
    for d_type in DIRECTIONS:
        for wname in ["[1,7]", "[15,28]"]:
            d = res["rq2_ddd"][d_type][wname]
            rw, rp, rb = d["dev_win"], d["dev_pick"], d["ban"]
            add(
                f"  {DIR_EN[d_type]:7s} | {wname:8s} (N={rw['n']:2d}) | DDD(Mode5-Mode1): "
                f"ΔWin={rw['coef']:+.2f}{rw['stars']:3s}({rw['se']:.2f}) | "
                f"ΔPick={rp['coef']:+.2f}{rp['stars']:3s}({rp['se']:.2f}) | "
                f"ΔBan={rb['coef']:+.2f}{rb['stars']:3s}({rb['se']:.2f})"
            )

    add("\n--- RQ1/RQ2 Supplement: Top-1000 (Mode 5) In-Game Combat Mediation [1,7] vs [-7,-1] (Truncated + Hero-Clustered SE) ---")
    for d_type in DIRECTIONS:
        m5 = res["mode5_mediation"][d_type]
        kda, mvp, med, dmg, gld = m5["kda"], m5["mvp"], m5["medal"], m5["dmg_pm"], m5["gold_pm"]
        add(
            f"  {DIR_EN[d_type]:7s} (N={kda['n']:2d}) | ΔKDA={kda['coef']:+.3f}{kda['stars']:3s}({kda['se']:.3f}) | "
            f"ΔMVP={mvp['coef']:+.2f}pp{mvp['stars']:3s}({mvp['se']:.2f}) | "
            f"ΔMedal={med['coef']:+.2f}pp{med['stars']:3s}({med['se']:.2f}) | "
            f"ΔDmg/min%={dmg['coef']:+.2f}%{dmg['stars']:3s}({dmg['se']:.2f}%) | "
            f"ΔGold/min%={gld['coef']:+.2f}%{gld['stars']:3s}({gld['se']:.2f}%)"
        )

    add("\n" + "=" * 96)
    add("Table 4 (RQ3 - Micro Spillover): Untreated Within-Role Peer Spillovers Saturated OLS (Event-Clustered SE)")
    add("=" * 96)
    for m in [1, 5]:
        mk = str(m)
        add(f"\n--- Tier {m}: {MODE_NAMES[m]} ---")
        for d_type in ["削弱", "增强"]:
            for ycol, ylbl in [("pick", "ΔP (raw pick)"), ("dev_win", "ΔW̃ (dev_win)"), ("win", "ΔW (raw win)")]:
                g = res["rq3_peer_spillover"][mk][d_type][ycol]
                t1, t2, t3 = g["Top3"], g["Mid"], g["Cold"]
                add(
                    f"  Within-role [{DIR_EN[d_type]:4s}] | {ylbl:13s} | "
                    f"Top-3={t1['coef']:+.3f}{t1['stars']:3s}({t1['se']:.3f}, N={t1['n']}) | "
                    f"Mid(4-10)={t2['coef']:+.3f}{t2['stars']:3s}({t2['se']:.3f}, N={t2['n']}) | "
                    f"Cold(11+)={t3['coef']:+.3f}{t3['stars']:3s}({t3['se']:.3f}, N={t3['n']})"
                )

    add("\n" + "=" * 96)
    add("Table 5 (RQ3 - Macro Holistic Balance): Regular Weekly (N=37) vs. Seasonal Overhaul (N=3) OLS (HC1 Robust SE)")
    add("=" * 96)
    for m in [1, 5]:
        mk = str(m)
        b_m = res["rq3_macro_balance"]["baseline"][mk]["metrics"]
        c_m = res["rq3_macro_balance"]["with_new_hero_control"][mk]["metrics"]
        add(f"\n--- Tier {m}: {MODE_NAMES[m]} (Post [1,7] vs. Pre [-7,-1]) ---")
        for reg_tag, rlbl in [("reg", "Regular Weekly (N=37)"), ("sea", "Seasonal Overhaul (N=3)")]:
            p90, eff, top5, wsd = b_m["p90_p10"][reg_tag], b_m["eff_n"][reg_tag], b_m["top5"][reg_tag], b_m["win_w_sd"][reg_tag]
            add(
                f"  [Baseline] {rlbl:24s} | "
                f"Δ(p90-p10)={p90['coef']:+.3f}{p90['stars']:3s}({p90['se']:.3f}) | "
                f"Δ(eff_N)={eff['coef']:+.2f}{eff['stars']:3s}({eff['se']:.2f}) | "
                f"Δ(top5%)={top5['coef']:+.2f}{top5['stars']:3s}({top5['se']:.2f}) | "
                f"Δ(win_w_sd)={wsd['coef']:+.4f}{wsd['stars']:3s}({wsd['se']:.4f})"
            )
        for reg_tag, rlbl in [("reg", "Regular +NewHero"), ("sea", "Seasonal +NewHero"), ("new_win", "NewHeroWindow Control")]:
            p90, eff, top5, wsd = c_m["p90_p10"][reg_tag], c_m["eff_n"][reg_tag], c_m["top5"][reg_tag], c_m["win_w_sd"][reg_tag]
            add(
                f"  [Robust]   {rlbl:24s} | "
                f"Δ(p90-p10)={p90['coef']:+.3f}{p90['stars']:3s}({p90['se']:.3f}) | "
                f"Δ(eff_N)={eff['coef']:+.2f}{eff['stars']:3s}({eff['se']:.2f}) | "
                f"Δ(top5%)={top5['coef']:+.2f}{top5['stars']:3s}({top5['se']:.2f}) | "
                f"Δ(win_w_sd)={wsd['coef']:+.4f}{wsd['stars']:3s}({wsd['se']:.4f})"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    datadir = "datas"
    outdir = os.path.join(datadir, "panel")
    os.makedirs(outdir, exist_ok=True)

    pe, hd, bi, panel_map, role_map, heroes_by_role, bidx_map, mech_map, dates_by_hero, new_days_set = load_all(datadir)
    ns_events = pe[pe["is_season"] == 0].copy()

    baselines, tier_shifts = compute_baselines_and_tier_shifts(ns_events, panel_map, dates_by_hero)
    rq1_es = compute_rq1_event_study(ns_events, panel_map, dates_by_hero)
    rq1_dr = compute_rq1_dose_response(ns_events, panel_map, dates_by_hero)
    rq2_ddd = compute_rq2_ddd(ns_events, panel_map, dates_by_hero)
    m5_mech = compute_mode5_mediation(ns_events, mech_map, dates_by_hero)
    rq3_peer = compute_rq3_peer_spillover(pe, ns_events, panel_map, role_map, heroes_by_role)
    rq3_macro = compute_rq3_macro_balance(pe, bidx_map, new_days_set)

    results = {
        "meta": {
            "date_min": str(hd["date"].min()),
            "date_max": str(hd["date"].max()),
            "n_days": int(hd["date"].nunique()),
            "n_heroes": int(hd["hero"].nunique()),
            "n_obs": int(len(hd)),
            "n_formal_events": int(len(pe)),
            "n_nonseason_events": int(len(ns_events)),
            "n_season_events": int((pe["is_season"] == 1).sum()),
            "n_patch_dates": int(pe["effective_date"].nunique()),
            "n_reg_dates": int(pe[pe["is_season"] == 0]["effective_date"].nunique()),
            "n_season_dates": int(pe[pe["is_season"] == 1]["effective_date"].nunique()),
            "n_treated_heroes": int(pe["hero"].nunique()),
            "direction_counts_all": {d: int((pe["direction"] == d).sum()) for d in DIRECTIONS},
            "direction_counts_ns": {d: int((ns_events["direction"] == d).sum()) for d in DIRECTIONS},
        },
        "baselines": baselines,
        "rq2_tier_shift": tier_shifts,
        "rq1_event_study": rq1_es,
        "rq1_dose_response": rq1_dr,
        "rq2_ddd": rq2_ddd,
        "mode5_mediation": m5_mech,
        "rq3_peer_spillover": rq3_peer,
        "rq3_macro_balance": rq3_macro,
    }

    json_path = os.path.join(outdir, "econometric_results.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    txt_report = format_report(results)
    txt_path = os.path.join(outdir, "econometric_results.txt")
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write(txt_report)

    print(txt_report)
    print(f"Wrote {json_path} and {txt_path}")


if __name__ == "__main__":
    main()
