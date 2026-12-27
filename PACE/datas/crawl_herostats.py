#!/usr/bin/env python3
"""Collect daily multi-tier hero statistics from pvp.mcxssg.net.

Source page: https://pvp.mcxssg.net/heroes
Queries GET /api/herostats?date=YYYY-MM-DD&gameMode=N for each date x tier,
saving both a structured CSV (matching the site's export schema plus date/heroId)
and the raw gzip-compressed JSON response.

Endpoint constraints (verified 2026-11-13):
  - Dates earlier than 2026-01-09 return HTTP 403
  - Current and future dates return HTTP 400 (available through yesterday)

Usage:
  python3 datas/crawl_herostats.py --start 2026-01-09 --end 2026-11-12 \
      --modes 5 1 3 4 --outdir datas --workers 2 --delay 0.3
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

API = "https://pvp.mcxssg.net/api/herostats"

# gameMode mapping from source page: 1=All Tiers, 3=1350+, 4=Top Ranked, 5=Top-1000 Apex
MODE_NAMES = {1: "All Tiers", 3: "1350+", 4: "Top Ranked", 5: "Top-1000 Apex",
              6: "Apex-6", 7: "Apex-7", 8: "Top-100 Apex", 9: "Apex-9"}

# CSV column order matching the upstream table export schema (Chinese headers preserved
# for downstream compatibility with build_panel.py and run_econometrics.py).
FIELDS: list[tuple[str, str]] = [
    ("winRate", "胜率"),
    ("pickRate", "出场率"),
    ("bpRate", "BP率"),
    ("firstRoundBanRate", "第一轮禁用率"),
    ("secondRoundBanRate", "第二轮禁用率"),
    ("weightedBanRate", "赋权禁用率"),
    ("weightedBpRate", "赋权BP率"),
    ("banRate", "禁用率"),
    ("avgOldMasterMatchScore", "巅峰均分"),
    ("qAreaTop10Power", "Q区国十"),
    ("qAreaTop100Power", "Q区国百"),
    ("aqAreaTop10Power", "aq国十"),
    ("aqAreaTop100Power", "aq国百"),
    ("iqAreaTop10Power", "iq国十"),
    ("iqAreaTop100Power", "iq国百"),
    ("avAreaTop10Power", "av国十"),
    ("avAreaTop100Power", "av国百"),
    ("ivAreaTop10Power", "iv国十"),
    ("ivAreaTop100Power", "iv国百"),
    ("avgKills", "场均击杀"),
    ("avgDeaths", "场均死亡"),
    ("avgAssists", "场均助攻"),
    ("kda", "KDA"),
    ("avgJoinGamePercent", "参团率"),
    ("avgTotalHurtHeroCntPercent", "输出占比"),
    ("avgDamagePerMinute", "分均输出"),
    ("avgTotalBeHurtedCntPercent", "承伤占比"),
    ("avgDamageTakenPerMinute", "分均承伤"),
    ("avgEconomyPerMinute", "分均经济"),
    ("avgEconomyPerGame", "局均经济"),
    ("avgHurtTransRate", "伤转"),
    ("avgDurationInSeconds", "平均时长"),
    ("avgCrowdControlTime", "控制时长"),
    ("avgHealDone", "治疗量"),
    ("avgDamageToBuildings", "对塔伤害"),
    ("avgCs", "分均补刀"),
    ("avgExperienceGained", "场均经验"),
    ("avgHeroLevel", "平均等级"),
    ("winMvpRate", "胜方MVP"),
    ("loseMvpRate", "败方MVP"),
    ("mvpRate", "MVP率"),
    ("goldMedalRate", "金牌率"),
    ("silverMedalRate", "银牌率"),
    ("medalRate", "拿牌率"),
    ("godLikeRate", "超神率"),
    ("earlyWinRate", "前期胜率"),
    ("midWinRate", "中期胜率"),
    ("lateWinRate", "后期胜率"),
    ("winRateDelta", "胜率日变化"),
    ("isWanqiang", "是否万强"),
    ("update", "数据更新"),
]

# Metadata fields preserved from raw JSON responses
META_FIELDS = ["baseHeroId", "avatarUrl", "dbUpdatedAt", "serverCached"]


def weighted_ban(row: dict) -> float:
    v = row.get("weightedBanRate")
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    return round(float(row.get("firstRoundBanRate") or 0)
                 + float(row.get("secondRoundBanRate") or 0) * 0.4, 2)


def economy_per_game(row: dict):
    try:
        rate = float(row["avgEconomyPerMinute"])
        dur = float(row["avgDurationInSeconds"])
    except (KeyError, TypeError, ValueError):
        return None
    return round(rate * dur / 60, 2)


def derive(row: dict) -> dict:
    """Compute front-end derived metrics."""
    out = dict(row)
    out["weightedBanRate"] = weighted_ban(row)
    out["weightedBpRate"] = round(float(row.get("pickRate") or 0) + out["weightedBanRate"], 2)
    out["bpRate"] = round(float(row.get("pickRate") or 0) + float(row.get("banRate") or 0), 2)
    out["medalRate"] = round(float(row.get("goldMedalRate") or 0)
                             + float(row.get("silverMedalRate") or 0), 2)
    out["mvpRate"] = round(float(row.get("winMvpRate") or 0)
                           + float(row.get("loseMvpRate") or 0), 2)
    out["avgEconomyPerGame"] = economy_per_game(row)
    return out


def cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "是" if v else "否"
    return str(v)


def row_to_csv(row: dict, day: str) -> list[str]:
    d = derive(row)
    line = [day, cell(row.get("heroId")), cell(row.get("heroName")), cell(row.get("roles"))]
    line += [cell(d.get(k)) for k, _ in FIELDS]
    line += [cell(row.get(k)) for k in META_FIELDS]
    return line


HEADER = (["日期", "英雄ID", "英雄", "分路"]
          + [title for _, title in FIELDS]
          + ["baseHeroId", "头像URL", "入库时间", "服务端缓存"])


def fetch(day: str, mode: int, retries: int = 5, timeout: int = 60):
    url = f"{API}?date={day}&gameMode={mode}"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
                    "Referer": "https://pvp.mcxssg.net/heroes",
                    "Accept": "application/json",
                })
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:200]
            last = f"HTTP {e.code}: {body}"
            if e.code in (400, 403, 404):
                break  # Date out of available range; do not retry
            time.sleep(min(2 ** attempt, 20))
        except Exception as e:  # Transient network error
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(last or "unknown error")


def daterange(start: str, end: str):
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    while d0 <= d1:
        yield d0.isoformat()
        d0 += timedelta(days=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-01-09")
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--modes", nargs="+", type=int, default=[5])
    ap.add_argument("--outdir", default="datas")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent worker threads (default: 2; keep low to respect source server)")
    ap.add_argument("--delay", type=float, default=0.3, help="Polite sleep delay in seconds before each request (default: 0.3)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    csv_dir, raw_dir = outdir / "csv", outdir / "raw"
    csv_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "failures.log"
    lock = threading.Lock()
    stats = {"ok": 0, "skip": 0, "empty": 0, "fail": 0}

    jobs = [(d, m) for d in daterange(args.start, args.end) for m in args.modes]
    todo = []
    for day, mode in jobs:
        stem = f"heroes_{day.replace('-', '')}_{mode}"
        if not args.force and (csv_dir / f"{stem}.csv").exists():
            stats["skip"] += 1
            continue
        todo.append((day, mode, stem))
    print(f"Total jobs: {len(jobs)}, already done: {stats['skip']}, queued: {len(todo)}", flush=True)

    def work(item):
        day, mode, stem = item
        if args.delay > 0:
            time.sleep(args.delay)
        data = fetch(day, mode)
        if not isinstance(data, list):
            raise RuntimeError(f"unexpected payload: {str(data)[:120]}")
        with gzip.open(raw_dir / f"{stem}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"date": day, "gameMode": mode, "data": data}, f, ensure_ascii=False)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\r\n")
        w.writerow(HEADER)
        for row in data:
            w.writerow(row_to_csv(row, day))
        (csv_dir / f"{stem}.csv").write_text("\ufeff" + buf.getvalue(), encoding="utf-8")
        return day, mode, len(data)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(work, it): it for it in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            day, mode, stem = futs[fut]
            try:
                d, m, rows = fut.result()
                with lock:
                    if rows == 0:
                        stats["empty"] += 1
                        note = "empty"
                    else:
                        stats["ok"] += 1
                        note = None
                if note:
                    with log_path.open("a") as f:
                        f.write(f"{d}\t{mode}\tempty\n")
            except Exception as e:
                with lock:
                    stats["fail"] += 1
                with log_path.open("a") as f:
                    f.write(f"{day}\t{mode}\t{e}\n")
                print(f"[FAIL] {day} mode={mode}: {e}", file=sys.stderr, flush=True)
            if n % 25 == 0 or n == len(todo):
                print(f"Progress {n}/{len(todo)}  ok={stats['ok']} empty={stats['empty']} "
                      f"fail={stats['fail']}", flush=True)

    write_manifest(outdir)
    print(f"Done: ok={stats['ok']} skip={stats['skip']} empty={stats['empty']} "
          f"fail={stats['fail']}")
    return 0 if stats["fail"] == 0 else 1


def write_manifest(outdir: Path) -> None:
    """Summarize downloaded files to audit missing dates."""
    rows = []
    for p in sorted((outdir / "csv").glob("heroes_*.csv")):
        parts = p.stem.split("_")
        day, mode = parts[1], parts[2]
        with p.open(encoding="utf-8-sig") as f:
            n = sum(1 for _ in csv.reader(f)) - 1
        raw = outdir / "raw" / f"{p.stem}.json.gz"
        rows.append([day, mode, MODE_NAMES.get(int(mode), mode), n,
                     p.stat().st_size, raw.stat().st_size if raw.exists() else 0])
    man = outdir / "manifest.csv"
    with man.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["date", "gameMode", "tier", "n_heroes", "csv_bytes", "raw_bytes"])
        w.writerows(rows)
    print(f"Manifest written to {man} ({len(rows)} files)")


if __name__ == "__main__":
    raise SystemExit(main())
