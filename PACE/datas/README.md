# `datas/` — Data Pipeline & Econometric Analysis

This directory contains the reproducible data collection, two-stage patch-note parsing, panel construction, and econometric estimation scripts for **PACE (Patch-induced Adjustment of Competitive Equilibrium)**, using daily multi-tier hero match statistics and formal-server balance patch announcements for *Honor of Kings*.

> **Note on Chinese String Literals**: Because both upstream data sources (`pvp.mcxssg.net/heroes` and Tencent's official `pvp.qq.com` patch announcements) are published in Chinese, the crawler and parser scripts retain the necessary Chinese keywords, regular expressions, and column/direction identifiers required to parse the live endpoints accurately.

---

## 1. Daily Multi-Tier Hero Statistics (`crawl_herostats.py`)

Data are fetched from the public statistics endpoint underlying [`pvp.mcxssg.net/heroes`](https://pvp.mcxssg.net/heroes) (`GET /api/herostats?date=YYYY-MM-DD&gameMode=N`). Each `date x skill-tier` query is saved as both a structured CSV (`datas/csv/heroes_YYYYMMDD_M.csv`) and the raw gzip-compressed JSON response (`datas/raw/heroes_YYYYMMDD_M.json.gz`).

### Skill Tiers (`gameMode`)

| `gameMode` (`M`) | Tier Label | Description |
|---|---|---|
| `1` | All Tiers | Full ranked population |
| `3` | 1350+ | Peak Tournament 1350+ rating |
| `4` | Top Ranked | High-tier ranked matches |
| `5` | Top-1000 Apex | Peak Top-1000 matches (primary high-skill tier) |

### Sample Coverage & Known Source Gaps

- **Sample window**: `2026-01-09` through `2026-11-12` (308 days x 4 tiers = 1,232 daily tier snapshots).
- **Endpoint constraints** (verified `2026-11-13`): dates earlier than `2026-01-09` return HTTP `403`; current and future dates return HTTP `400` (data are available through yesterday).
- **Source-side missing days**: Modes `1`, `3`, and `4` return empty arrays on `2026-05-01` through `2026-05-04` and `2026-05-06`, whereas Mode `5` has complete 133-hero records on those dates. These gaps originate from the upstream server and are treated as missing in panel construction.

### Derived Front-End Metrics

The collector replicates the front-end computed fields from the source table:

- `weightedBanRate = firstRoundBanRate + 0.4 * secondRoundBanRate`
- `weightedBpRate = pickRate + weightedBanRate`
- `bpRate = pickRate + banRate`
- `medalRate = goldMedalRate + silverMedalRate`
- `mvpRate = winMvpRate + loseMvpRate`
- `avgEconomyPerGame = avgEconomyPerMinute * avgDurationInSeconds / 60`

Lower tiers (`1`, `3`, `4`) do not report Top-1000 combat sub-metrics (those columns remain empty). Percentage ratios such as `avgTotalHurtHeroCntPercent` are stored in `[0, 1]`, while `winRate`, `pickRate`, and `banRate` are in percentage points (`0–100`).

---

## 2. Two-Stage Formal Patch Parser (`crawl_patch_notes.py`)

Official hero balance announcements are fetched from `pvp.qq.com` (`apps.game.qq.com`) and processed via a decoupled two-stage architecture strictly restricted to **live formal-server standard 5v5 ranked matches**:

```bash
python3 datas/crawl_patch_notes.py --start 2026-01-09 --end 2026-11-12 --outdir datas --force
```

### Stage 1: Formal-Server Filtering & Raw Clause Extraction (`patch_raw_descriptions.csv`)

1. **Non-formal and arcade-mode exclusion**: Drops test-server/preview notices at the list level, and parses HTML heading hierarchy (`<h1>` hero-adjustment and base-stat sections, or `<p><strong>` headers for short hotfixes) to exclude embedded arcade/limited-time modes.
2. **Structure-preserving HTML parsing**: Splits lines only at block-level tags (`<h1-6>`, `<p>`, `<li>`, `<br>`) while stripping inline `<span>`/`<strong>` tags to prevent broken hero names or split formulas; resolves multi-hero `&` headers, icon-only hero headers via corpus-wide `<img>` URL mapping, and next-morning balance announcement alignment.

### Stage 2: Formula-Level Scoring & Direction Classification (`patch_events.csv`)

1. **Formula curve evaluation**: Parses level-scaling formulas `A(±g/Lv)` and ranges `A~B` across early/mid/late levels, plus multi-attribute scaling (`Ad`, bonus `Ad`, `Ap`, `%max HP`, `%bonus HP`, `%lost HP`) and multi-projectile multipliers under a unified mid-game benchmark (`AD = 500`, `AP = 800`, `HP = 6500`).
2. **Cross-unit normalization**: Converts percentage vs. flat movement speed (`1% ≈ 3.6` flat) and flat vs. percentage cooldown reductions into comparable relative strength shifts (`net_rel`).
3. **Qualitative mechanism polarity**: Scores non-numeric mechanical changes (added/removed effects, cooldown trigger timing, crit/untargetable changes).
4. **Validation**: Across `2026-01-09` to `2026-11-12`, the parser yields **133 formal-server hero adjustment events** across 40 patch dates (**56 Buff, 27 Nerf, 50 Balance, 0 unclassified**), achieving **100% agreement (39/39)** with official title labels where named.

---

## 3. Panel Construction (`build_panel.py`)

```bash
python3 datas/build_panel.py --datadir datas --outdir datas/panel
```

Merges daily hero statistics (`datas/csv/`) with `datas/patch_events.csv` using only the Python standard library and outputs:

- `hero_day.csv.gz`: Main panel (`159,442` hero-day-tier rows = 133 heroes x 308 days x 4 tiers, net of upstream missing days and deduplicated child hero forms).
- `event_panel.csv.gz`: Stacked event-study panel across relative days `k in [-14, 28]` with an `overlap_event` indicator for adjacent patches within ±8 days.
- `balance_index.csv`: Daily x tier macro concentration and fairness indices (`minmax`, `p90-p10`, `p75-p25`, `std`, `CV`, `HHI`, `N_eff = 1/HHI`, `top1`/`top5` share, and pick-weighted win-rate SD) computed for both all heroes and untreated heroes.
- `treat_by_lag_decile.csv`: Diagnostic table of patch probability by lagged pick/win-rate deviation decile.
- `build_report.md` & `panel_meta.json`: Integrity checks and build metadata.

### Key Construction Notes

- **Demeaned outcomes**: `dev_pick_day` and `dev_win_day` subtract the same-day, same-tier median among untreated heroes to absorb daily common shocks.
- **Season vs. regular patches**: `patch_ns`, `B_ns`, and `N_ns` exclude major seasonal overhaul patches (`is_season == 1`); `season_window` flags `±7` days around seasonal launches.
- **New heroes**: Identified by panel entry date (`is_new` = first 14 days in panel).
- **Sub-form deduplication**: Lower tiers split one dual-form hero into parent + two 5-digit child IDs (summing pick rates above 100%); child IDs are dropped when the parent ID exists on the same date and tier.

---

## 4. Econometric Estimation (`run_econometrics.py`)

```bash
python3 datas/run_econometrics.py
```

Runs all OLS specifications (`numpy`, `pandas`, `statsmodels`) with cluster-robust or HC1 standard errors and writes `datas/panel/econometric_results.txt` and `datas/panel/econometric_results.json`:

- **Table 0 (Pre-Patch Baselines)**: `[-7, -1]` win/pick baselines for non-season patches (`N = 97`).
- **Table 1 (RQ2 Tier Shifts)**: Short-run `[1, 7]` and long-run `[15, 28]` net effects across all 4 tiers (truncated at subsequent patches; hero-clustered SEs).
- **Table 2 & 2b (RQ1 Event Study & Dose-Response)**: Daily stacked event study with event fixed effects (`[-7, -1] = 0`) and continuous patch-intensity (`net_rel`) week-1 regressions.
- **Table 3 & 3b (RQ2 Cross-Tier DDD & Combat Mediation)**: `m = 5` vs. `m = 1` DDD and Top-1000 in-game combat performance channels (`KDA`, `MVP rate`, `medal rate`, `damage/min`, `gold/min`).
- **Table 4 (RQ3 Peer Spillovers)**: Saturated OLS on untreated within-role peers grouped by pre-patch share rank (`Top-3`, `Mid 4–10`, `Cold 11+`; event-clustered SEs).
- **Table 5 (RQ3 Macro Balance)**: Regular weekly patches (`N = 37`) vs. seasonal overhauls (`N = 3`) on macro balance indices (baseline + `NewHeroWindow` control; HC1 SEs).
