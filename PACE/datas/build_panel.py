#!/usr/bin/env python3
"""Build the hero-by-day-by-tier panel and macro balance indices from datas/csv/ and patch_events.csv.

Usage (from repository root):

    python3 datas/build_panel.py --datadir datas --outdir datas/panel

Outputs:
    hero_day.csv.gz         Main panel: date x tier x hero with treatment, event time, and demeaned outcomes
    event_panel.csv.gz      Stacked event-study panel: event x relative day k
    balance_index.csv       Daily x tier macro balance indices (quantile spread, variance, HHI, top1/top5, etc.)
    treat_by_lag_decile.csv Diagnostic table: lagged deviation decile vs. patch probability
    build_report.md         Integrity checks and variable definitions
    panel_meta.json         Build metadata

Uses only the Python standard library; reads datas/csv and datas/patch_events.csv read-only.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import glob
import gzip
import json
import math
import os
import statistics
from collections import defaultdict
from datetime import date, datetime, timedelta

MODE_NAMES = {1: "All Tiers", 3: "1350+", 4: "Top Ranked", 5: "Top-1000 Apex"}
PRIMARY_MODE = 5
BUFF, NERF = "增强", "削弱"

HERO_DAY_COLS = [
    "date", "mode", "hero_id", "hero", "role", "win", "pick", "ban", "bp",
    "bp_weighted", "peak_score", "win_change", "patch_any", "B", "N", "neutral",
    "directed", "net_rel", "n_docs", "n_heroes_doc", "season", "title_named",
    "patch_ns", "B_ns", "N_ns", "days_since_patch", "days_to_next_patch",
    "n_patched_today", "hero_age", "is_new", "days_in_mode", "late_roster",
    "is_new_lead", "cal_week", "med_pick_day", "dev_pick_day", "med_pick_week",
    "dev_pick_week", "dev_pick_day_lag1", "med_win_day", "dev_win_day",
    "med_win_week", "dev_win_week", "dev_win_day_lag1", "season_window",
    "primary_mode", "dow",
]

EVENT_PANEL_COLS = [
    "event_id", "hero_id", "event_date", "date", "k", "direction", "is_season",
    "n_heroes_in_doc", "mode", "hero", "win", "pick", "dev_pick_day",
    "dev_win_day", "n_patched_today", "season_window", "is_new", "overlap_event",
]

BALANCE_INDEX_COLS = [
    "date", "mode", "n_heroes", "n_control", "n_zero_pick",
    "pick_n", "pick_sum", "pick_min", "pick_max", "pick_minmax",
    "pick_p90_p10", "pick_p75_p25", "pick_mean", "pick_sd", "pick_cv",
    "pick_hhi", "pick_eff_n", "pick_top1", "pick_top5",
    "pickc_n", "pickc_sum", "pickc_min", "pickc_max", "pickc_minmax",
    "pickc_p90_p10", "pickc_p75_p25", "pickc_mean", "pickc_sd", "pickc_cv",
    "pickc_hhi", "pickc_eff_n", "pickc_top1", "pickc_top5",
    "win_n", "win_sum", "win_min", "win_max", "win_minmax",
    "win_p90_p10", "win_p75_p25", "win_mean", "win_sd", "win_cv",
    "win_weighted_sd", "pick_sum_ok",
]


def _float_or_none(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear interpolation percentile matching numpy.percentile."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def load_herostats(datadir: str, modes: list[int]) -> list[dict]:
    mode_set = set(modes)
    rows: list[dict] = []
    for path in sorted(glob.glob(os.path.join(datadir, "csv", "heroes_*.csv"))):
        stem = os.path.basename(path)[:-4]
        _, day, m_str = stem.split("_")
        mode = int(m_str)
        if mode not in mode_set:
            continue
        dt_str = f"{day[:4]}-{day[4:6]}-{day[6:8]}"
        dt_obj = date(int(day[:4]), int(day[4:6]), int(day[6:8]))
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                rows.append({
                    "date": dt_str,
                    "date_obj": dt_obj,
                    "mode": mode,
                    "hero_id": int(r["英雄ID"]),
                    "hero": r["英雄"].strip(),
                    "role": (r.get("分路") or "").strip(),
                    "win": _float_or_none(r.get("胜率")),
                    "pick": _float_or_none(r.get("出场率")),
                    "ban": _float_or_none(r.get("禁用率")),
                    "bp": _float_or_none(r.get("BP率")),
                    "bp_weighted": _float_or_none(r.get("赋权BP率")),
                    "peak_score": _float_or_none(r.get("巅峰均分")),
                    "win_change": _float_or_none(r.get("胜率日变化")),
                })
    if not rows:
        raise SystemExit("No CSV files found; run crawl_herostats.py first.")
    return rows


def drop_child_forms(panel: list[dict]) -> list[dict]:
    parents = {(r["date"], r["mode"], r["hero_id"]) for r in panel}
    kept: list[dict] = []
    dropped_names: dict[tuple[str, int], int] = {}
    dropped_cnt = 0
    for r in panel:
        hid = r["hero_id"]
        if hid > 10000 and (r["date"], r["mode"], hid // 100) in parents:
            dropped_cnt += 1
            dropped_names[(r["hero"], hid)] = 1
        else:
            kept.append(r)
    if dropped_cnt:
        desc = ", ".join(f"{h}({i})" for h, i in sorted(dropped_names, key=lambda x: x[1]))
        print(f"Dropped child hero forms: {desc} ({dropped_cnt} rows total)")
    return kept


def load_patch_events(datadir: str, hero_map: dict[str, int]) -> list[dict]:
    path = os.path.join(datadir, "patch_events.csv")
    pe: list[dict] = []
    missing: set[str] = set()
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r.get("is_test_server") or 0) != 0:
                continue
            h = r["hero"].strip()
            if h not in hero_map:
                missing.add(h)
                continue
            d_str = r["effective_date"].strip()
            d_obj = date.fromisoformat(d_str)
            direction = (r.get("direction") or "").strip()
            pe.append({
                "date": d_str,
                "date_obj": d_obj,
                "hero": h,
                "hero_id": hero_map[h],
                "direction": direction,
                "is_buff": 1 if direction == BUFF else 0,
                "is_nerf": 1 if direction in (NERF, "降温") else 0,
                "is_neutral": 1 if direction == "平衡" else 0,
                "is_directed": 1 if direction != "" else 0,
                "net_rel": _float_or_none(r.get("net_rel")),
                "is_season": int(r.get("is_season") or 0),
                "n_heroes_in_doc": int(r.get("n_heroes_in_doc") or 0),
                "title_named": int(r.get("title_named") or 0),
            })
    if missing:
        raise SystemExit(f"Unmatched hero names in patch_events.csv: {sorted(missing)}")
    pe.sort(key=lambda x: (x["date"], x["hero_id"]))
    return pe


def collapse_treatment(pe: list[dict]) -> dict[tuple[str, int], dict]:
    by_key: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in pe:
        by_key[(r["date"], r["hero_id"])].append(r)
    out: dict[tuple[str, int], dict] = {}
    for key, items in by_key.items():
        nets = [x["net_rel"] for x in items if x["net_rel"] is not None]
        ns_items = [x for x in items if x["is_season"] == 0]
        out[key] = {
            "patch_any": 1,
            "B": max(x["is_buff"] for x in items),
            "N": max(x["is_nerf"] for x in items),
            "neutral": max(x["is_neutral"] for x in items),
            "directed": max(x["is_directed"] for x in items),
            "net_rel": (sum(nets) / len(nets)) if nets else None,
            "n_docs": len(items),
            "n_heroes_doc": max(x["n_heroes_in_doc"] for x in items),
            "season": max(x["is_season"] for x in items),
            "title_named": max(x["title_named"] for x in items),
            "patch_ns": 1 if ns_items else 0,
            "B_ns": max((x["is_buff"] for x in ns_items), default=0),
            "N_ns": max((x["is_nerf"] for x in ns_items), default=0),
        }
    return out


def build_all(panel: list[dict], pe: list[dict], new_days: int, season_halfwidth: int) -> list[str]:
    treat_map = collapse_treatment(pe)
    # Number of treated heroes per date
    day_patch_cnt: dict[str, int] = defaultdict(int)
    hero_ev_dates: dict[int, list[date]] = defaultdict(list)
    for r in pe:
        day_patch_cnt[r["date"]] += 1
        if r["date_obj"] not in hero_ev_dates[r["hero_id"]]:
            hero_ev_dates[r["hero_id"]].append(r["date_obj"])
    for hid in hero_ev_dates:
        hero_ev_dates[hid].sort()

    # Hero global first-appearance date and tier-specific first-appearance date
    sample_start = min(r["date_obj"] for r in panel)
    hero_launch: dict[int, date] = {}
    mode_first: dict[tuple[int, int], date] = {}
    for r in panel:
        hid = r["hero_id"]
        d = r["date_obj"]
        if hid not in hero_launch or d < hero_launch[hid]:
            hero_launch[hid] = d
        mk = (r["mode"], hid)
        if mk not in mode_first or d < mode_first[mk]:
            mode_first[mk] = d

    season_dates = sorted({r["date_obj"] for r in pe if r["is_season"] == 1})

    # Populate treatment indicators and event-time distances
    for r in panel:
        d_str = r["date"]
        d_obj = r["date_obj"]
        hid = r["hero_id"]
        t = treat_map.get((d_str, hid))
        if t:
            r.update(t)
        else:
            r.update({
                "patch_any": 0, "B": 0, "N": 0, "neutral": 0, "directed": 0,
                "net_rel": None, "n_docs": 0, "n_heroes_doc": 0, "season": 0,
                "title_named": 0, "patch_ns": 0, "B_ns": 0, "N_ns": 0,
            })

        # days_since_patch (<= t) & days_to_next_patch (> t)
        ev_list = hero_ev_dates.get(hid, [])
        if ev_list:
            idx = bisect.bisect_right(ev_list, d_obj)
            r["days_since_patch"] = (d_obj - ev_list[idx - 1]).days if idx > 0 else None
            r["days_to_next_patch"] = float((ev_list[idx] - d_obj).days) if idx < len(ev_list) else None
        else:
            r["days_since_patch"] = None
            r["days_to_next_patch"] = None

        r["n_patched_today"] = day_patch_cnt.get(d_str, 0)
        ld = hero_launch[hid]
        r["hero_age"] = (d_obj - ld).days
        r["is_new"] = 1 if (ld > sample_start and r["hero_age"] < new_days) else 0
        mfd = mode_first[(r["mode"], hid)]
        r["days_in_mode"] = (d_obj - mfd).days
        r["late_roster"] = 1 if (mfd - ld).days > 7 else 0
        iso_yr, iso_wk, iso_dow = d_obj.isocalendar()
        r["cal_week"] = f"{iso_yr:04d}-{iso_wk:02d}"
        r["season_window"] = 1 if any(abs((d_obj - sd).days) <= season_halfwidth for sd in season_dates) else 0
        r["primary_mode"] = 1 if r["mode"] == PRIMARY_MODE else 0
        r["dow"] = d_obj.weekday()

    # Compute same-day and same-week untreated hero medians
    day_ctrl_pick: dict[tuple[str, int], list[float]] = defaultdict(list)
    day_ctrl_win: dict[tuple[str, int], list[float]] = defaultdict(list)
    wk_ctrl_pick: dict[tuple[int, str], list[float]] = defaultdict(list)
    wk_ctrl_win: dict[tuple[int, str], list[float]] = defaultdict(list)

    for r in panel:
        if r["patch_any"] == 0:
            if r["pick"] is not None:
                day_ctrl_pick[(r["date"], r["mode"])].append(r["pick"])
                wk_ctrl_pick[(r["mode"], r["cal_week"])].append(r["pick"])
            if r["win"] is not None:
                day_ctrl_win[(r["date"], r["mode"])].append(r["win"])
                wk_ctrl_win[(r["mode"], r["cal_week"])].append(r["win"])

    med_pick_d = {k: statistics.median(v) for k, v in day_ctrl_pick.items() if v}
    med_win_d = {k: statistics.median(v) for k, v in day_ctrl_win.items() if v}
    med_pick_w = {k: statistics.median(v) for k, v in wk_ctrl_pick.items() if v}
    med_win_w = {k: statistics.median(v) for k, v in wk_ctrl_win.items() if v}

    for r in panel:
        mpd = med_pick_d.get((r["date"], r["mode"]))
        mpw = med_pick_w.get((r["mode"], r["cal_week"]))
        mwd = med_win_d.get((r["date"], r["mode"]))
        mww = med_win_w.get((r["mode"], r["cal_week"]))
        r["med_pick_day"] = mpd
        r["dev_pick_day"] = (r["pick"] - mpd) if (r["pick"] is not None and mpd is not None) else None
        r["med_pick_week"] = mpw
        r["dev_pick_week"] = (r["pick"] - mpw) if (r["pick"] is not None and mpw is not None) else None
        r["med_win_day"] = mwd
        r["dev_win_day"] = (r["win"] - mwd) if (r["win"] is not None and mwd is not None) else None
        r["med_win_week"] = mww
        r["dev_win_week"] = (r["win"] - mww) if (r["win"] is not None and mww is not None) else None

    # Sort by (mode, hero_id, date) to compute lag1 and is_new_lead
    panel.sort(key=lambda x: (x["mode"], x["hero_id"], x["date"]))
    n_rows = len(panel)
    for i, r in enumerate(panel):
        if i > 0 and panel[i - 1]["mode"] == r["mode"] and panel[i - 1]["hero_id"] == r["hero_id"]:
            r["dev_pick_day_lag1"] = panel[i - 1]["dev_pick_day"]
            r["dev_win_day_lag1"] = panel[i - 1]["dev_win_day"]
        else:
            r["dev_pick_day_lag1"] = None
            r["dev_win_day_lag1"] = None
        if i + 1 < n_rows and panel[i + 1]["mode"] == r["mode"] and panel[i + 1]["hero_id"] == r["hero_id"]:
            r["is_new_lead"] = panel[i + 1]["is_new"]
        else:
            r["is_new_lead"] = 0

    panel.sort(key=lambda x: (x["mode"], x["date"], x["hero_id"]))
    return [sd.isoformat() for sd in season_dates]


def compute_balance_index(panel: list[dict], min_n: int) -> list[dict]:
    by_dm: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r in panel:
        by_dm[(r["mode"], r["date"])].append(r)
    rows: list[dict] = []
    for (mode, d_str), g in sorted(by_dm.items()):
        ctrl = [r for r in g if r["patch_any"] == 0]
        row: dict = {
            "date": d_str,
            "mode": mode,
            "n_heroes": len(g),
            "n_control": len(ctrl),
            "n_zero_pick": sum(1 for r in g if r["pick"] == 0),
        }
        for tag, sub in [("pick", g), ("pickc", ctrl), ("win", g)]:
            col = "pick" if tag.startswith("pick") else "win"
            vals = sorted(r[col] for r in sub if r[col] is not None)
            if len(vals) < min_n:
                continue
            n_v = len(vals)
            s_v = sum(vals)
            mean_v = s_v / n_v
            sd_v = statistics.stdev(vals) if n_v > 1 else float("nan")
            row[f"{tag}_n"] = n_v
            row[f"{tag}_sum"] = s_v
            row[f"{tag}_min"] = vals[0]
            row[f"{tag}_max"] = vals[-1]
            row[f"{tag}_minmax"] = vals[-1] - vals[0]
            row[f"{tag}_p90_p10"] = _percentile(vals, 90) - _percentile(vals, 10)
            row[f"{tag}_p75_p25"] = _percentile(vals, 75) - _percentile(vals, 25)
            row[f"{tag}_mean"] = mean_v
            row[f"{tag}_sd"] = sd_v
            row[f"{tag}_cv"] = (sd_v / mean_v) if (n_v > 1 and mean_v > 0) else float("nan")
            if col == "pick":
                shares = [v / s_v for v in reversed(vals)]
                hhi = sum(sh * sh for sh in shares)
                row[f"{tag}_hhi"] = hhi
                row[f"{tag}_eff_n"] = (1.0 / hhi) if hhi > 0 else float("nan")
                row[f"{tag}_top1"] = shares[0]
                row[f"{tag}_top5"] = sum(shares[:5])
            else:
                wp_pairs = [(r["win"], r["pick"]) for r in g if r["win"] is not None and r["pick"] is not None]
                w_sum = sum(p for _, p in wp_pairs)
                w_mean = sum(w * p for w, p in wp_pairs) / w_sum
                w_var = sum(p * ((w - w_mean) ** 2) for w, p in wp_pairs) / w_sum
                row[f"{tag}_weighted_sd"] = math.sqrt(w_var)
        row["pick_sum_ok"] = 1 if abs(row.get("pick_sum", 0.0) - 1000.0) <= 5.0 else 0
        rows.append(row)
    return rows


def compute_event_panel(panel: list[dict], pe: list[dict], kmin: int, kmax: int) -> list[dict]:
    by_hd: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r in panel:
        by_hd[(r["hero_id"], r["date"])].append(r)

    own_dates: dict[int, list[date]] = defaultdict(list)
    for ev in pe:
        own_dates[ev["hero_id"]].append(ev["date_obj"])

    ev_rows: list[dict] = []
    for ev in pe:
        hid = ev["hero_id"]
        ed_obj = ev["date_obj"]
        ed_str = ev["date"]
        ev_id = ed_str.replace("-", "") + f"_{hid}"
        others = [d for d in own_dates[hid] if d != ed_obj]
        overlap = 1 if any(abs((d - ed_obj).days) <= 8 for d in others) else 0
        for k in range(kmin, kmax + 1):
            cur_d = (ed_obj + timedelta(days=k)).isoformat()
            for pr in by_hd.get((hid, cur_d), []):
                ev_rows.append({
                    "event_id": ev_id,
                    "hero_id": hid,
                    "event_date": ed_str,
                    "date": cur_d,
                    "k": k,
                    "direction": ev["direction"],
                    "is_season": ev["is_season"],
                    "n_heroes_in_doc": ev["n_heroes_in_doc"],
                    "mode": pr["mode"],
                    "hero": pr["hero"],
                    "win": pr["win"],
                    "pick": pr["pick"],
                    "dev_pick_day": pr["dev_pick_day"],
                    "dev_win_day": pr["dev_win_day"],
                    "n_patched_today": pr["n_patched_today"],
                    "season_window": pr["season_window"],
                    "is_new": pr["is_new"],
                    "overlap_event": overlap,
                })
    ev_rows.sort(key=lambda x: (x["mode"], x["event_date"], x["hero_id"], x["k"]))
    return ev_rows


def compute_treat_by_lag_decile(panel: list[dict], mode: int) -> list[dict]:
    sub = [r for r in panel if r["mode"] == mode and r["dev_pick_day_lag1"] is not None]
    out: list[dict] = []
    for col, name in [("dev_pick_day_lag1", "pick"), ("dev_win_day_lag1", "win")]:
        by_day: dict[str, list[dict]] = defaultdict(list)
        for r in sub:
            if r[col] is not None:
                by_day[r["date"]].append(r)
        dec_buckets: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for d_str, items in by_day.items():
            # average rank pct matching pandas rank(pct=True)
            vals = sorted(x[col] for x in items)
            n_d = len(vals)
            for x in items:
                v = x[col]
                lo = bisect.bisect_left(vals, v)
                hi = bisect.bisect_right(vals, v)
                avg_rank = 0.5 * (lo + 1 + hi)
                pct = avg_rank / n_d
                dec = min(int(pct * 10), 9)
                dec_buckets[dec].append((x["patch_any"], v))
        for dec in range(10):
            b = dec_buckets.get(dec, [])
            if not b:
                continue
            n_b = len(b)
            out.append({
                "decile": dec,
                "n": n_b,
                "treat_rate": sum(p for p, _ in b) / n_b,
                "mean_lag_dev": sum(v for _, v in b) / n_b,
                "outcome": name,
            })
    return out


def _fmt(val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default="datas")
    ap.add_argument("--outdir", default="datas/panel")
    ap.add_argument("--modes", nargs="+", type=int, default=[1, 3, 4, 5])
    ap.add_argument("--new-hero-days", type=int, default=14)
    ap.add_argument("--kmin", type=int, default=-14)
    ap.add_argument("--kmax", type=int, default=28)
    ap.add_argument("--season-window", type=int, default=7)
    ap.add_argument("--min-heroes-index", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    raw = load_herostats(args.datadir, args.modes)
    n_raw = len(raw)
    panel = drop_child_forms(raw)

    hero_map: dict[str, int] = {}
    for r in panel:
        if r["hero"] not in hero_map:
            hero_map[r["hero"]] = r["hero_id"]

    pe = load_patch_events(args.datadir, hero_map)
    season_dates = build_all(panel, pe, args.new_hero_days, args.season_window)
    idx = compute_balance_index(panel, args.min_heroes_index)
    ev = compute_event_panel(panel, pe, args.kmin, args.kmax)
    diag = compute_treat_by_lag_decile(panel, PRIMARY_MODE)

    out_panel = os.path.join(args.outdir, "hero_day.csv.gz")
    with gzip.open(out_panel, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HERO_DAY_COLS)
        for r in panel:
            w.writerow([_fmt(r.get(c)) for c in HERO_DAY_COLS])

    out_ev = os.path.join(args.outdir, "event_panel.csv.gz")
    with gzip.open(out_ev, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EVENT_PANEL_COLS)
        for r in ev:
            w.writerow([_fmt(r.get(c)) for c in EVENT_PANEL_COLS])

    out_idx = os.path.join(args.outdir, "balance_index.csv")
    with open(out_idx, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(BALANCE_INDEX_COLS)
        for r in idx:
            w.writerow([_fmt(r.get(c)) for c in BALANCE_INDEX_COLS])

    out_diag = os.path.join(args.outdir, "treat_by_lag_decile.csv")
    with open(out_diag, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["decile", "n", "treat_rate", "mean_lag_dev", "outcome"])
        w.writeheader()
        w.writerows(diag)

    empty_days: set[str] = set()
    for mode in args.modes:
        csv_days = {
            os.path.basename(p).split("_")[1]
            for p in glob.glob(os.path.join(args.datadir, "csv", f"heroes_*_{mode}.csv"))
        }
        with_rows = {r["date"].replace("-", "") for r in panel if r["mode"] == mode}
        empty_days |= (csv_days - with_rows)

    # Integrity checks
    seen_keys = set()
    dup = 0
    for r in panel:
        k = (r["date"], r["mode"], r["hero_id"])
        if k in seen_keys:
            dup += 1
        seen_keys.add(k)
    worst = max(abs(r["pick_sum"] - 1000.0) for r in idx)
    mode_days = {m: len({r["date"] for r in panel if r["mode"] == m}) for m in sorted(args.modes)}
    n_ev = len(pe)
    n_ev_dates = len({r["date"] for r in pe})
    n_ev_heroes = len({r["hero_id"] for r in pe})
    n_buff = sum(r["is_buff"] for r in pe)
    n_nerf = sum(r["is_nerf"] for r in pe)
    n_neut = sum(r["is_neutral"] for r in pe)
    n_undir = sum(1 - r["is_directed"] for r in pe)
    n_seas = sum(r["is_season"] for r in pe)
    n_seas_dates = len({r["date"] for r in pe if r["is_season"] == 1})

    first_obs: dict[int, str] = {}
    for r in panel:
        hid = r["hero_id"]
        if hid not in first_obs or r["date"] < first_obs[hid]:
            first_obs[hid] = r["date"]
    unusable = [r for r in pe if r["date"] < first_obs.get(r["hero_id"], "9999")]

    late_pairs: dict[tuple[int, str], str] = {}
    for r in panel:
        if r["late_roster"] == 1:
            mk = (r["mode"], r["hero"])
            if mk not in late_pairs or r["date"] < late_pairs[mk]:
                late_pairs[mk] = r["date"]

    bad_sum = [r for r in idx if r["pick_sum_ok"] == 0]
    win_missing = sum(1 for r in panel if r["win"] is None)
    all_heroes = len({r["hero_id"] for r in panel})
    all_dates = sorted({r["date"] for r in panel})

    checks = [
        ("(date, mode, hero_id) unique", dup == 0, f"duplicates: {dup}"),
        ("Daily pick-rate sum near 1000%", worst < 5.0, f"max deviation: {worst:.2f} pp"),
        ("Days covered by tier", True, "; ".join(f"{MODE_NAMES[m]}={mode_days[m]}" for m in sorted(args.modes))),
        ("Empty CSV days (source gap)", True, ", ".join(sorted(empty_days)) if empty_days else "none"),
        ("Formal events / dates / heroes", True, f"{n_ev} / {n_ev_dates} / {n_ev_heroes}"),
        ("Direction coverage", True, f"Buff {n_buff}, Nerf {n_nerf}, Balance {n_neut}, Unclassified {n_undir}"),
        ("Seasonal patch events", True, f"{n_seas} rows across {n_seas_dates} dates"),
        (
            "Treated observation share by tier",
            True,
            "; ".join(
                f"{MODE_NAMES[m]}={100.0 * sum(r['patch_any'] for r in panel if r['mode'] == m) / sum(1 for r in panel if r['mode'] == m):.3f}%"
                for m in sorted(args.modes)
            ),
        ),
        ("Missing win rate", True, f"{win_missing} rows ({100.0 * win_missing / len(panel):.3f}%)"),
        ("Total heroes in panel", True, f"{all_heroes}"),
        (
            "Patches prior to hero panel entry",
            len(unusable) == 0,
            f"{len(unusable)} events: " + ("; ".join(f"{r['hero']} {r['date']}" for r in unusable) or "none"),
        ),
        (
            "Late-listed heroes in lower tiers (>7 days after release)",
            True,
            f"{len(late_pairs)} tier-hero pairs: "
            + ("; ".join(f"{h}@{MODE_NAMES[m]}({d})" for (m, h), d in sorted(late_pairs.items())) or "none"),
        ),
        (
            "Anomalous pick-rate sum days (source side)",
            len(bad_sum) == 0,
            "; ".join(f"{r['date']}/{MODE_NAMES[r['mode']]}={r['pick_sum']:.2f}" for r in bad_sum) or "none",
        ),
    ]

    meta = {
        "generated_by": "datas/build_panel.py",
        "modes": {str(m): MODE_NAMES[m] for m in args.modes},
        "primary_mode": PRIMARY_MODE,
        "rows_raw": n_raw,
        "rows_panel": len(panel),
        "heroes": all_heroes,
        "dates": len(all_dates),
        "date_range": [all_dates[0], all_dates[-1]],
        "new_hero_days": args.new_hero_days,
        "event_window": [args.kmin, args.kmax],
        "season_window_halfwidth": args.season_window,
        "season_dates": season_dates,
        "events_formal": n_ev,
        "event_dates": n_ev_dates,
        "empty_csv_days": sorted(empty_days),
        "outcome_definition": "dev_{pick,win} = own value - median over heroes untreated that day (week version uses same week)",
        "treated_rows": sum(r["patch_any"] for r in panel),
    }
    with open(os.path.join(args.outdir, "panel_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    zero_rows = [r for r in idx if r["pick_min"] == 0]
    nonzero_rows = [r for r in idx if r["pick_min"] > 0]
    lines = [
        "# Panel Build Report",
        "",
        f"Panel has {len(panel)} rows, {all_heroes} heroes, {len(all_dates)} days ({all_dates[0]} to {all_dates[-1]}), tiers: "
        + ", ".join(f"{m}={MODE_NAMES[m]}" for m in args.modes)
        + ".",
        "",
        "## Integrity Checks",
        "",
    ]
    for name, ok, detail in checks:
        lines.append(f"- {name}: {'PASS' if ok else 'WARN'} ({detail})")
    lines.extend([
        "",
        "## Why p90-p10 Replaces minmax for Macro Balance",
        "",
        f"Median daily pick-rate minmax is {statistics.median(r['pick_minmax'] for r in idx):.2f}, "
        f"while median p90-p10 is {statistics.median(r['pick_p90_p10'] for r in idx):.2f}. "
        f"Across {len(zero_rows)} tier-days where min equals 0 (after {min(r['date'] for r in zero_rows) if zero_rows else 'N/A'} due to newly listed 0.00% heroes), "
        f"minmax collapses to max (median {statistics.median(r['pick_minmax'] for r in zero_rows):.2f}) vs. {statistics.median(r['pick_minmax'] for r in nonzero_rows):.2f} on non-zero-min days. "
        "Therefore p90-p10 is used as the primary spread metric.",
        "",
        "## Key Variables (hero_day.csv.gz)",
        "",
        "- pick / win / ban / bp: raw hero-day outcomes",
        "- dev_pick_day / dev_win_day: deviation from same-day untreated hero median (primary outcome)",
        "- dev_pick_week / dev_win_week: deviation from same-week untreated hero median",
        "- dev_*_lag1: one-day lagged deviations",
        "- patch_any / B / N / neutral: formal-server patch indicators from two-stage parser",
        "- patch_ns / B_ns / N_ns: non-season patch indicators",
        f"- season_window: +/-{args.season_window} days around seasonal patch dates",
        "- days_since_patch / days_to_next_patch: days to nearest patch",
        f"- is_new / is_new_lead: new-hero launch window ({args.new_hero_days} days) and 1-day lead",
        "- hero_age: days since hero's first appearance across any tier",
        "- days_in_mode: days since hero's first appearance in the current tier",
        "- late_roster: indicator for heroes appearing >7 days later in a lower tier",
    ])
    with open(os.path.join(args.outdir, "build_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n".join(f"{n}: {'ok' if ok else 'WARN'} ({d})" for n, ok, d in checks))
    print(f"\nWrote {out_panel} ({len(panel)} rows)")


if __name__ == "__main__":
    main()
