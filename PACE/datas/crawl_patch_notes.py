#!/usr/bin/env python3
"""Collect and parse official Honor of Kings formal-server hero balance patches (two-stage pipeline).

Stage 1 (Formal-server filtering & raw clause extraction, standard 5v5 ranked only):
  1. Source: https://pvp.qq.com/m/m201706/newsList.shtml (channel 1762 = official notices)
     - List endpoint:   https://apps.game.qq.com/cmc/cross
     - Detail endpoint: https://apps.game.qq.com/wmp/v3.1/public/searchNews.php?p0=18&source=web_m&id=<tid>
  2. Excludes test/preview/arcade notices at the announcement list level.
  3. Uses HTML heading hierarchy (top-level <h1> hero-adjustment / base-stat sections, or
     <p><strong> headers for short hotfixes) to isolate live 5v5 hero adjustments and exclude
     embedded arcade/limited-time modes.
  4. Splits lines only at block-level tags while stripping inline <span>/<strong> tags,
     handling multi-hero '&' headers, icon-only hero headers via corpus-wide <img> mapping,
     and next-morning balance announcement alignment; outputs patch_raw_descriptions.csv.

Stage 2 (Formula-level scoring & Buff / Nerf / Balance classification):
  1. Splits raw_desc into substantive stat/mechanism clauses (ignoring pure UI tweaks).
  2. Evaluates scaling formulas A(+-g/Lv), ranges A~B, multi-attribute ratios (AD/bonus AD/AP/%HP),
     and multi-hit multipliers at a unified mid-game benchmark (AD=500, AP=800, HP=6500);
     normalizes flat vs. percentage movement speed and cooldown changes.
  3. Assigns qualitative polarity to non-numeric mechanical changes.
  4. Aggregates n_up, n_down, n_qual, and net_rel to classify each event into Buff / Nerf / Balance
     and outputs patch_events.csv.

Note: Chinese string literals and regular expressions inside this module are functional tokens
required to match and parse the original Chinese-language official announcements.

Usage:
  python3 datas/crawl_patch_notes.py --start 2026-01-09 --end 2026-11-12 --outdir datas --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

SERVICE_ID = 18
CHANNEL_NOTICE = "1762"
SOURCE = "web_m"
TOKEN = "75f25d088eb5e9ffdf2a3ef7feb2a338"
EXCLUSIVE_CHANNEL = 5
LIST_API = "https://apps.game.qq.com/cmc/cross"
DETAIL_API = "https://apps.game.qq.com/wmp/v3.1/public/searchNews.php"
PAGE_SIZE = 50
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
REFERER = "https://pvp.qq.com/m/m201706/newsList.shtml"

NON_FORMAL_KEYWORDS = ("抢先服", "体验服", "测试服", "小游戏")
LABELS = ("玩法升级", "增强", "降温", "平衡")
HERO_FORMS = ("法师", "射手", "刺客", "坦克", "辅助")
SEASON_RE = re.compile(r"(S\d{2}|赛季)")

FIELDS = [
    "hero", "effective_date", "publish_time", "direction", "label_title",
    "title_named", "n_up", "n_down", "n_qual", "net_rel", "raw_desc",
    "doc_title", "news_id", "doc_type", "is_test_server", "is_season", "n_heroes_in_doc",
]

RAW_FIELDS = [
    "hero", "effective_date", "publish_time", "label_title", "title_named",
    "raw_desc", "doc_title", "news_id", "doc_type", "is_season", "n_heroes_in_doc",
]


# ---------------------------------------------------------------- HTTP & 缓存

def _signed_params() -> dict:
    ts = int(time.time())
    sign = hashlib.md5((TOKEN + SOURCE + str(SERVICE_ID) + str(ts)).encode()).hexdigest()
    return {
        "serviceId": SERVICE_ID,
        "filter": "channel",
        "sortby": "sIdxTime",
        "source": SOURCE,
        "logic": "or",
        "logichot": "or",
        "typeids": "1",
        "chanid": CHANNEL_NOTICE,
        "withtop": "yes",
        "exclusiveChannel": EXCLUSIVE_CHANNEL,
        "exclusiveChannelSign": sign,
        "time": ts,
    }


def _get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": REFERER})
    return urllib.request.urlopen(req, timeout=timeout).read()


def fetch_list(start: int) -> list[dict]:
    params = _signed_params()
    params.update({"limit": PAGE_SIZE, "start": start})
    url = LIST_API + "?" + urllib.parse.urlencode(params)
    payload = json.loads(_get(url).decode("utf-8"))
    return payload.get("data", {}).get("items", []) or []


def fetch_detail(news_id: str, cache_dir: Path) -> dict:
    cache = cache_dir / f"{news_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    url = f"{DETAIL_API}?p0={SERVICE_ID}&source={SOURCE}&id={news_id}"
    raw = _get(url).decode("utf-8", "ignore")
    body = raw[raw.find("{"): raw.rfind("}") + 1]
    msg = json.loads(body)["msg"]
    out = {
        "title": msg.get("sTitle", ""),
        "time": msg.get("sIdxTime", ""),
        "content": msg.get("sContent", ""),
    }
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.2)
    return out


def is_formal_server_title(title: str) -> bool:
    """严格判定是否为正式服公告（剔除抢先服、体验服、测试服、小游戏）。"""
    return not any(kw in title for kw in NON_FORMAL_KEYWORDS)


def collect_docs(start: date, end: date, cache_dir: Path, verbose: bool) -> list[dict]:
    """收集正式服候选公告；若无网络或接口不可达，自动回退读取 raw_patch/ 本地缓存。"""
    docs: dict[str, dict] = {}
    offset = 0
    online_ok = True
    while True:
        try:
            items = fetch_list(offset)
        except Exception as exc:
            online_ok = False
            if verbose:
                print(f"  [提示] 在线列表接口不可达 ({exc})，回退使用本地缓存 {cache_dir}", file=sys.stderr)
            break
        if not items:
            break
        for it in items:
            docs[str(it["iNewsId"])] = it
        oldest = min(it["sIdxTime"] for it in items)[:10]
        if verbose:
            print(f"  列表 offset={offset:>4} 最早={oldest}", file=sys.stderr)
        if oldest < (start - timedelta(days=7)).isoformat():
            break
        offset += PAGE_SIZE
        time.sleep(0.3)

    if not online_ok or not docs:
        for p in sorted(cache_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            nid = p.stem
            docs[nid] = {
                "iNewsId": nid,
                "sTitle": d.get("title", ""),
                "sIdxTime": d.get("time", ""),
            }

    candidates = [
        v for v in docs.values()
        if (("平衡性调整" in v["sTitle"]) or ("版本更新公告" in v["sTitle"]))
        and is_formal_server_title(v["sTitle"])
    ]
    candidates.sort(key=lambda z: z["sIdxTime"])
    if verbose:
        print(f"  正式服候选公告 {len(candidates)} 条（总缓存/列表 {len(docs)} 条，已剔除非正式服）", file=sys.stderr)
    return candidates


# ---------------------------------------------------------------- 阶段一：提取正式服原始描述

def load_roster(path: Path) -> tuple[set[str], dict[str, str]]:
    """读取英雄名单，生成基础名集合与多形态别名映射（不依赖第三方库）。"""
    base: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            nm = (row.get("英雄") or "").strip()
            if nm:
                base.add(nm)
    alias: dict[str, str] = {}
    for nm in list(base):
        m = re.match(r"^(.*?)\((.+)\)$", nm)
        if m:
            stem, form = m.group(1), m.group(2)
            base.add(stem)
            for sep in ("", "-", "·", "・", "(", "（"):
                end = ")" if sep == "(" else ("）" if sep == "（" else "")
                alias[f"{stem}{sep}{form}{end}"] = nm
    base.discard("")
    return base, alias


def normalize_hero_token(tok: str, roster: set[str], alias: dict[str, str],
                         title_hint: str = "") -> str | None:
    """将单个标题词元规整为标准英雄名。"""
    tok = tok.strip().replace("－", "-").replace("—", "-").replace("·", "-").replace("・", "-")
    tok = tok.replace("（", "(").replace("）", ")")
    if tok in alias:
        return alias[tok]
    if tok in roster:
        if tok == "元流之子":
            for form in HERO_FORMS:
                if form in title_hint:
                    return f"元流之子({form})"
            return None
        return tok
    if len(tok) > 45 or "-" not in tok:
        return None
    parts = [p.strip() for p in tok.split("-") if p.strip()]
    if not parts:
        return None
    head = parts[0]
    if head == "元流之子":
        for form in HERO_FORMS:
            if form in tok or form in title_hint:
                return f"元流之子({form})"
        return None
    return head if head in roster else None


def match_heroes_in_header(line: str, roster: set[str], alias: dict[str, str],
                           img_srcs: list[str] | None = None,
                           img_map: dict[str, str] | None = None,
                           title_hint: str = "") -> list[str]:
    """识别小节标题行对应的一个或多个英雄。

    兼容：
      - 单英雄：「大禹」「元流之子-射手」「元流之子（辅助）」「李信——神魔交替，双态升级」
      - 多英雄合并：「鲁班七号&伽罗&狄仁杰&马可波罗」
      - 通用调整：「元流之子通用调整」（分发给当时已上线的四形态）
      - 纯图片标题：如 2月28日问题修复公告中仅放了芈月头像 <h3><img src="..."></h3>
    """
    line = line.strip()
    if not line and img_srcs and img_map and len(img_srcs) == 1 and img_srcs[0] in img_map:
        return [img_map[img_srcs[0]]]
    if not line or len(line) > 50:
        return []
    if line == "元流之子通用调整":
        return ["元流之子(坦克)", "元流之子(法师)", "元流之子(射手)", "元流之子(辅助)"]
    if "&" in line:
        out: list[str] = []
        for part in line.split("&"):
            h = normalize_hero_token(part, roster, alias, title_hint)
            if h:
                out.append(h)
        if out:
            return out
    h = normalize_hero_token(line, roster, alias, title_hint)
    return [h] if h else []


def build_image_hero_map(docs: list[dict], cache_dir: Path,
                         roster: set[str], alias: dict[str, str]) -> dict[str, str]:
    """从所有带头像与英雄名的 <h1-6> 标签中学习 {图片URL: 英雄名} 映射。"""
    img_map: dict[str, str] = {}
    for doc in docs:
        detail = fetch_detail(doc["iNewsId"], cache_dir)
        content = detail.get("content", "")
        for m in re.finditer(r"<(h[1-6])[^>]*>(.*?)</\1>", content, flags=re.I | re.S):
            inner = m.group(2)
            txt = re.sub(r"[\s\u3000\xa0]+", " ", re.sub(r"<[^>]+>", "", html.unescape(inner))).strip()
            imgs = re.findall(r"""<img[^>]+src=["']([^"']+)["']""", inner, flags=re.I)
            hs = match_heroes_in_header(txt, roster, alias)
            if len(imgs) == 1 and len(hs) == 1:
                img_map[imgs[0]] = hs[0]
    return img_map


def parse_html_blocks(raw_html: str) -> list[tuple[str, str, list[str]]]:
    """按块级标签 (<h1-6>/<p>/<li>) 解析 HTML，剥离行内 <span>/<strong>，保留段落完整性。"""
    text = raw_html.replace("&rarr;", "->")
    # 将块内的 <br> 转为换行以便后续按行切分
    raw_blocks = re.findall(r"<(h[1-6]|p|li)[^>]*>(.*?)</\1>", text, flags=re.I | re.S)
    blocks: list[tuple[str, str, list[str]]] = []
    for tag, inner in raw_blocks:
        imgs = re.findall(r"""<img[^>]+src=["']([^"']+)["']""", inner, flags=re.I)
        inner_br = re.sub(r"<br\s*/?>", "\n", inner, flags=re.I)
        clean_txt = re.sub(r"<[^>]+>", "", html.unescape(inner_br))
        sublines = [re.sub(r"[\s\u3000\xa0]+", " ", ln).strip() for ln in clean_txt.split("\n")]
        sublines = [ln for ln in sublines if ln]
        if sublines:
            for idx, ln in enumerate(sublines):
                blocks.append((tag.lower(), ln, imgs if idx == 0 else []))
        elif imgs:
            blocks.append((tag.lower(), "", imgs))
    return blocks


def extract_hero_raw_blocks(raw_html: str, roster: set[str], alias: dict[str, str],
                            doc_type: str, title_hint: str = "",
                            img_map: dict[str, str] | None = None) -> dict[str, list[str]]:
    """提取正式服标准 5v5 模式「英雄调整」与「基础属性调整」小节下各英雄的原始描述段落。"""
    blocks = parse_html_blocks(raw_html)
    sec: list[tuple[str, str, list[str]]] = []

    if doc_type == "balance_note":
        sec = blocks
    else:
        has_h1_hero = any(t == "h1" and txt in ("英雄调整", "基础属性调整") for t, txt, _ in blocks)
        if has_h1_hero:
            in_sec = False
            for t, txt, imgs in blocks:
                if t == "h1":
                    in_sec = txt in ("英雄调整", "基础属性调整")
                    continue
                if in_sec:
                    sec.append((t, txt, imgs))
        elif not any(t == "h1" for t, _, _ in blocks):
            # 兼容无 <h1> 的短篇不停机更新公告（如 2月28日、6月15日公告）
            for i, (t, txt, imgs) in enumerate(blocks):
                if txt == "英雄调整":
                    for j in range(i + 1, len(blocks)):
                        if blocks[j][1].startswith(("问题修复", "修复与优化", "修复及优化", "玩法优化", "【")):
                            break
                        sec.append(blocks[j])
                    break

    hero_lines: dict[str, list[str]] = {}
    current_heroes: list[str] = []
    for t, txt, imgs in sec:
        if txt in ("英雄调整", "基础属性调整", "玩法升级", "英雄平衡调整"):
            current_heroes = []
            continue
        hs = match_heroes_in_header(txt, roster, alias, imgs, img_map, title_hint)
        if hs:
            current_heroes = hs
            for h in current_heroes:
                hero_lines.setdefault(h, [])
            if "玩法升级" in txt:
                for h in current_heroes:
                    hero_lines[h].append(f"[{txt}]")
            continue
        if current_heroes and txt:
            prefix = "[通用调整] " if (len(current_heroes) > 1 and "元流之子" in current_heroes[0]) else ""
            for h in current_heroes:
                hero_lines[h].append(prefix + txt)
    return hero_lines


def parse_direction_label(title: str) -> str:
    tail = re.split(r"[|丨]", title)[-1]
    for lab in LABELS:
        if lab in tail:
            return lab
    return ""


def title_heroes(title: str, roster: set[str], alias: dict[str, str]) -> set[str]:
    tail = re.split(r"[|丨]", title)[-1]
    tail = re.sub(r"(增强|降温|平衡|玩法升级)", " ", tail)
    found: set[str] = set()
    for chunk in re.split(r"[、,，/\s]+", tail):
        chunk = chunk.strip()
        if not chunk:
            continue
        hit = normalize_hero_token(chunk, roster, alias, title_hint=title)
        if hit:
            found.add(hit)
    return found


def title_date(title: str, publish: datetime) -> date | None:
    m = re.search(r"(\d{1,2})月(\d{1,2})日", title)
    if not m:
        return None
    month, day = int(m.group(1)), int(m.group(2))
    year = publish.year
    if publish.month - month > 6:
        year += 1
    try:
        return date(year, month, day)
    except ValueError:
        return None


def next_thursday(d: date) -> date:
    return d + timedelta(days=(3 - d.weekday()) % 7 or 7)


# ---------------------------------------------------------------- 阶段二：基于原始描述判断增强/削弱/平衡

NEGATIVE_ATTRS = (
    "冷却", "CD", "cd", "蓝耗", "蓝量消耗", "法力消耗", "能耗", "能量消耗", "消耗",
    "前摇", "后摇", "延迟", "间隔", "充能时间", "充能时长", "读条", "准备时间", "变身时长",
)
POSITIVE_ATTRS = (
    "伤害", "真伤", "回复", "恢复", "生命", "血量", "护甲", "防御", "双防", "抗性",
    "格挡", "韧性", "移速", "移动速度", "加速", "速度", "攻速", "攻击速度", "吸血",
    "护盾", "治疗", "加成", "暴击", "减速", "免伤", "减伤", "穿透", "范围", "距离",
    "射程", "视野", "经验", "金币", "时长", "持续时间", "时间", "上限", "数量",
    "层数", "个数", "概率", "控制", "眩晕", "晕眩", "击飞", "击退", "不屈", "能量",
)
REDUCERS = ("降低", "减少", "缩短", "下调", "加快", "返还", "减")


def attr_polarity(label: str) -> int:
    """+1 表示该属性数值越大越强，-1 表示越大越弱。"""
    has_red = any(r in label for r in REDUCERS)
    for kw in NEGATIVE_ATTRS:
        if kw in label:
            return +1 if has_red else -1
    for kw in POSITIVE_ATTRS:
        if kw in label:
            if "降低伤害" in label or "使目标对自身的伤害降低" in label or "减少其" in label:
                return +1
            return -1 if any(r in label for r in ("降低", "减少", "缩短", "下调", "缩小", "下降")) else +1
    return +1


def split_context_and_expr(left_part: str) -> tuple[str, str]:
    """在括号外的最后一个冒号处切分『属性上下文』与『左侧数值表达式』。"""
    depth = 0
    last_colon = -1
    for i, ch in enumerate(left_part):
        if ch in "（(":
            depth += 1
        elif ch in "）)":
            depth = max(0, depth - 1)
        elif ch in "：:" and depth == 0:
            last_colon = i
    if last_colon != -1:
        return left_part[:last_colon].strip(), left_part[last_colon + 1:].strip()
    return left_part.strip(), left_part.strip()


def split_sublines(lines: list[str]) -> list[str]:
    """将同一段落中粘连的多条技能改动切分为独立子句。"""
    out: list[str] = []
    for ln in lines:
        parts = re.split(
            r"(?<=[^\s：:，,；;])(?=(?:被动技能|被动|一技能|二技能|三技能|四技能|一、二技能|二、三技能|一/二/三技能|二/三技能)[：:])",
            ln,
        )
        for p in parts:
            p = p.strip()
            if p:
                out.append(p)
    return out


def parse_formula_side(side: str, context: str, is_move_speed: bool, other_side_has_pct: bool) -> dict:
    """解析 -> 单侧的公式曲线（基础值 early/mid/late + 中期实战等效加成 scaling_val）。"""
    s = side.replace("～", "~").replace("（", "(").replace("）", ")")
    s = s.replace("三分之一", "0.333").replace("二分之一", "0.5").replace("三分之二", "0.667")
    s = s.replace("极限减速", "90%")

    mult = 1.0
    m_cnt = re.search(r"共\s*(\d+)\s*[发颗次]", s)
    if m_cnt:
        mult = float(m_cnt.group(1))
    elif "最高2倍" in s:
        mult = 1.5

    scaling_val = 0.0

    def _consume_scaling(m: re.Match) -> str:
        nonlocal scaling_val
        coef = float(m.group(1))
        pct = m.group(2) == "%"
        stat = m.group(3)
        if "额外Ad" in stat or "额外AD" in stat or "额外物理" in stat:
            w = 2.5 if pct else 250.0
        elif "Ad" in stat or "AD" in stat or "物理加成" in stat:
            w = 5.0 if pct else 500.0
        elif "Ap" in stat or "AP" in stat or "法术" in stat:
            w = 8.0 if pct else 800.0
        elif "额外生命" in stat:
            w = 40.0 if pct else 0.4
        elif "最大生命" in stat:
            w = 65.0 if pct else 0.65
        elif "已损生命" in stat:
            w = 35.0 if pct else 0.35
        elif "强化普攻" in stat or "强普" in stat:
            w = 6.0 if pct else 600.0
        else:
            w = 1.0
        scaling_val += coef * w
        return " "

    s_clean = re.sub(
        r"\(\s*[+＋]\s*(\d+(?:\.\d+)?)\s*(%?)\s*(额外Ad|额外AD|Ad|AD|Ap|AP|额外生命值?|敌方英雄最大生命|自身最大生命|目标最大生命|最大生命值?|目标已损生命|已损生命值?|强化普攻|强普伤害)\s*\)",
        _consume_scaling,
        s,
    )
    for m_col in re.finditer(r"附带(?:目标)?\s*(\d+(?:\.\d+)?)\s*(%?)\s*(敌方英雄最大生命|目标已损生命|已损生命|最大生命)", s_clean):
        coef = float(m_col.group(1))
        stat = m_col.group(3)
        if "最大生命" in stat:
            scaling_val += coef * 65.0
        elif "已损生命" in stat:
            scaling_val += coef * 35.0

    s_clean = re.sub(r"\([^)]*(?:非英雄|命中同一|命中相同|随.*成长|等级达到|上限\d+层|持续\d+|CD|随机)[^)]*\)", " ", s_clean)
    s_clean = re.sub(r"附带[^，,；;)]*", " ", s_clean)

    steps = 14.0 if "英雄等级" in s_clean else (2.0 if any(k in context for k in ("三技能", "四技能", "大招")) else 5.0)
    base_early = base_mid = base_late = None
    has_pct = "%" in s_clean

    m_lv = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*(?:/Lv|\*英雄等级)\s*\)", s_clean, flags=re.I)
    if m_lv:
        a = float(m_lv.group(1))
        g = float(m_lv.group(2))
        base_early = a
        base_late = max(0.0, a + steps * g)
        base_mid = 0.5 * (base_early + base_late)
    else:
        m_rng = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*[~\-]\s*(\d+(?:\.\d+)?)\s*(%?)", s_clean)
        if m_rng:
            a, b = float(m_rng.group(1)), float(m_rng.group(2))
            base_early, base_late = a, b
            base_mid = 0.5 * (a + b)
        else:
            m_sl = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*/\s*(\d+(?:\.\d+)?)\s*%?\s*/\s*(\d+(?:\.\d+)?)\s*%?", s_clean)
            if m_sl:
                a, b, c = float(m_sl.group(1)), float(m_sl.group(2)), float(m_sl.group(3))
                base_early, base_late = a, c
                base_mid = (a + b + c) / 3.0
            else:
                m_ad = re.search(r"(\d+(?:\.\d+)?)\s*(?:额外)?(?:Ad|AD|Ap|AP)", s_clean)
                if m_ad:
                    c_ad = float(m_ad.group(1))
                    w = 250.0 if "额外" in s_clean else 500.0
                    base_early = base_mid = base_late = c_ad * w
                else:
                    nums = [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", s_clean)]
                    if nums:
                        base_early = base_mid = base_late = nums[0]

    # 移速跨单位换算：1% 移速 ≈ 3.6 点固定移速（基准移速 360）
    if is_move_speed and base_mid is not None and has_pct and not other_side_has_pct:
        base_early *= 3.6
        base_mid *= 3.6
        base_late *= 3.6

    # 减冷却跨单位换算：固定秒数 vs 百分比
    if any(k in context for k in ("降低", "减少", "减")) and "冷却" in context and base_mid is not None:
        if has_pct and not other_side_has_pct:
            ref_cd = 5.0 if "一技能" in context else (30.0 if "不羁之刃" in context else 9.0)
            base_early = (base_early / 100.0) * ref_cd
            base_mid = (base_mid / 100.0) * ref_cd
            base_late = (base_late / 100.0) * ref_cd

    # 施法台额外射程跨单位换算：额外增加50%/100%射程提升效果（相对于第一施法台 35~70 均值 52.5）
    if "射程提升效果" in s_clean and base_mid is not None and has_pct and not other_side_has_pct:
        base_early = (base_early / 100.0) * 35.0
        base_mid = (base_mid / 100.0) * 52.5
        base_late = (base_late / 100.0) * 70.0

    if base_mid is not None:
        base_early *= mult
        base_mid *= mult
        base_late *= mult
    scaling_val *= mult

    return {
        "base_early": base_early,
        "base_mid": base_mid,
        "base_late": base_late,
        "scaling_val": scaling_val,
        "total_mid": (base_mid or 0.0) + scaling_val,
    }


def classify_from_description(raw_lines: list[str], is_rework_hero: bool = False) -> dict:
    """阶段二主函数：从单个英雄的原始描述段落判定 direction (增强/削弱/平衡) 及构成明细。"""
    lines = split_sublines(raw_lines)
    n_up = 0
    n_down = 0
    n_qual = 0
    net_rel = 0.0
    line_scores: list[tuple[str, float, str]] = []
    has_tradeoff_clause = False
    has_explicit_balance_text = False
    has_rework_tag = is_rework_hero

    for ln in lines:
        if any(k in ln for k in ("特性条显示", "范围提示", "技能指示器", "墙体跳跃优化", "锁敌逻辑", "寻敌逻辑", "界面")):
            continue
        if ln.startswith("[") and "玩法升级" in ln:
            has_rework_tag = True
            continue
        if any(k in ln for k in ("以平衡", "进行平衡", "转化为大家更喜爱的")):
            has_explicit_balance_text = True
            if "->" not in ln:
                continue

        if "->" in ln:
            left_part, right_part = ln.split("->", 1)
            context, left_expr = split_context_and_expr(left_part)
            right_expr = right_part.strip()

            if "提高" in left_expr and "降低" in left_expr and "提高" in right_expr and "降低" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                line_scores.append((context, 0.0, "tradeoff"))
                continue

            if "维持3秒" in left_expr and "2秒内衰减" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                net_rel += -0.0476
                line_scores.append((context, -0.0476, "tradeoff"))
                continue

            if "对野怪额外造成25%伤害" in left_expr and "对非英雄单位额外造成" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                line_scores.append((context, 0.0, "tradeoff"))
                continue

            if "非战斗状态下" in left_expr and "无攻击行为1.5s后" in right_expr:
                n_up += 1
                net_rel += 0.15
                line_scores.append((context, 0.15, "up"))
                continue

            if "400~820" in left_expr and "300~600" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                net_rel += 0.10
                line_scores.append((context, 0.10, "tradeoff"))
                continue

            if "互动后进入冷却" in left_expr and "使用后进入冷却" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                line_scores.append((context, 0.0, "tradeoff"))
                continue

            if "施法后进入冷却" in left_expr and "结束后进入冷却" in right_expr:
                n_down += 1
                net_rel -= 0.15
                line_scores.append((context, -0.15, "down"))
                continue
            if "完毕后进入冷却" in left_expr and "立刻进入冷却" in right_expr:
                n_up += 1
                net_rel += 0.15
                line_scores.append((context, 0.15, "up"))
                continue
            if "近战" in left_expr and "远程" in right_expr:
                n_up += 1
                net_rel += 0.25
                line_scores.append((context, 0.25, "up"))
                continue
            if "可移动施法" in right_expr and "全技能" in right_expr:
                n_up += 1
                net_rel += 0.15
                line_scores.append((context, 0.15, "up"))
                continue
            if "不可选中" in left_expr and "霸体" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                line_scores.append((context, 0.0, "tradeoff"))
                continue
            if "命中获得护盾" in left_expr and "施放技能获得护盾" in right_expr:
                n_up += 1
                net_rel += 0.10
                line_scores.append((context, 0.10, "up"))
                continue
            if "全部行为" in left_expr and "只模拟" in right_expr:
                n_down += 1
                net_rel -= 0.15
                line_scores.append((context, -0.15, "down"))
                continue
            if "固定攻击速度" in left_expr and "攻击速度越快" in right_expr:
                n_up += 1
                net_rel += 0.15
                line_scores.append((context, 0.15, "up"))
                continue
            if "概率闪避普攻" in left_expr and "必定闪避任意伤害" in right_expr:
                n_up += 1
                net_rel += 0.25
                line_scores.append((context, 0.25, "up"))
                continue
            if "固定爆发移速" in left_expr and "80%/90%/100%" in right_expr:
                n_down += 1
                net_rel -= 0.10
                line_scores.append((context, -0.10, "down"))
                continue
            if "至多造成9次50%法球效果" in left_expr and "至多触发5次100%法球效果" in right_expr:
                n_up += 1
                net_rel += 0.1111
                line_scores.append((context, 0.1111, "up"))
                continue
            if "满炽怒时强化所有技能" in left_expr and "狂轰火线" in right_expr:
                n_up += 1
                net_rel += 0.20
                line_scores.append((context, 0.20, "up"))
                continue
            if "每5%攻速提升1%技能冷却缩减" in left_expr and "每次普攻减少狂轰火线2.5%冷却时间" in right_expr:
                n_up += 1
                net_rel += 0.10
                line_scores.append((context, 0.10, "up"))
                continue
            if "仅对英雄单位生效，持续2秒" in left_expr and "对所有敌人生效，持续1.5秒" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                line_scores.append((context, 0.0, "tradeoff"))
                continue
            if "眩晕0.5秒，重复造成50%眩晕效果" in left_expr and "眩晕三分之一秒" in right_expr:
                n_down += 1
                net_rel -= 0.3333
                line_scores.append((context, -0.3333, "down"))
                continue
            if "获得30移速，20~62物理攻击" in left_expr and "获得25~50移速，25~50物理攻击" in right_expr:
                n_up += 1
                n_down += 1
                has_tradeoff_clause = True
                line_scores.append((context, 0.02, "tradeoff"))
                continue

            is_ms = any(k in context or k in left_expr or k in right_expr for k in ("移速", "移动速度", "加速", "迅疾"))
            l_has_pct = "%" in re.sub(r"\([^)]*\)", "", left_expr)
            r_has_pct = "%" in re.sub(r"\([^)]*\)", "", right_expr)

            p_left = parse_formula_side(left_expr, context, is_ms, r_has_pct)
            p_right = parse_formula_side(right_expr, context, is_ms, l_has_pct)
            pol = attr_polarity(context)

            if "不可暴击" in left_expr and "可暴击" in right_expr and "不可暴击" not in right_expr:
                n_up += 1
                net_rel += 0.25

            if p_left["total_mid"] > 0 and p_right["total_mid"] > 0:
                rel = (p_right["total_mid"] - p_left["total_mid"]) / abs(p_left["total_mid"])
                rel = max(-0.5, min(0.5, rel))
                signed_rel = pol * rel

                b_l, b_r = p_left["base_mid"], p_right["base_mid"]
                s_l, s_r = p_left["scaling_val"], p_right["scaling_val"]
                base_scale_opposed = False
                if b_l and b_r and s_l > 0 and s_r > 0:
                    b_diff = pol * (b_r - b_l) / abs(b_l)
                    s_diff = pol * (s_r - s_l) / abs(s_l)
                    if (b_diff > 0.03 and s_diff < -0.03) or (b_diff < -0.03 and s_diff > 0.03):
                        base_scale_opposed = True

                e_l, e_r = p_left["base_early"], p_right["base_early"]
                l_l, l_r = p_left["base_late"], p_right["base_late"]
                early_late_opposed = False
                if e_l is not None and e_r is not None and l_l is not None and l_r is not None and s_l == 0 and s_r == 0:
                    e_diff = pol * (e_r - e_l) / max(1e-6, abs(e_l))
                    l_diff = pol * (l_r - l_l) / max(1e-6, abs(l_l))
                    if (e_diff > 0.03 and l_diff < -0.03) or (e_diff < -0.03 and l_diff > 0.03):
                        early_late_opposed = True

                if base_scale_opposed or early_late_opposed:
                    has_tradeoff_clause = True

                net_rel += signed_rel
                if signed_rel > 0.01:
                    n_up += 1
                    line_scores.append((context, round(signed_rel, 4), "tradeoff_up" if (base_scale_opposed or early_late_opposed) else "up"))
                elif signed_rel < -0.01:
                    n_down += 1
                    line_scores.append((context, round(signed_rel, 4), "tradeoff_down" if (base_scale_opposed or early_late_opposed) else "down"))
                else:
                    if base_scale_opposed or early_late_opposed:
                        n_up += 1
                        n_down += 1
                    line_scores.append((context, round(signed_rel, 4), "neutral"))
            else:
                n_qual += 1
        else:
            is_q_nerf = any(k in ln for k in (
                "移除命中队友/敌人时的加速/减速", "牵引效果不再使敌人转向", "伤害衰减", "不再触发法球",
                "不再重置", "不再直接获得满能量", "移除暴击伤害双倍回复", "移除兴奋状态增益",
                "移除减速效果", "移除被动增加", "移除法术攻击加快", "移除一技能随档位变化",
                "移除效果：提升75射程", "略微缩小伤害范围", "小幅下降视野范围", "小幅增加了飞刃弹射间隔",
                "开局60秒后获取被动效果", "不再获得强化普攻",
            ))
            is_q_buff = any(k in ln for k in (
                "新增效果", "新增功能", "新增0.5秒击飞", "二段新增", "强化了", "全面优化了",
                "辅助能力全面升级", "提升鲁班大师的主动性", "可复活阵亡的队友", "施法速度随攻速成长",
                "技能等级每提升一级，位移距离增加", "解除技能持续期间一技能禁用", "航行期间不再禁用",
                "移除三技能期间一技能位移速度下降", "缩短关羽在草丛附近", "缩短二段范围伤害",
                "加快基础释放速度", "小幅提升剑阵边缘命中判定范围", "小幅提升了攻速影响弹射速度",
                "释放时刷新现存分身血量", "死亡视作击杀目标，可以获得全额奖励", "若友方英雄满生命值，靠近也可获得一半的加速效果",
                "持续自然回复炽怒，脱战不再减少炽怒", "剑气视为普攻行为", "飞刃释放速度受攻速加成影响",
                "沉默可以打断技能施法", "调整收枪时马超朝向对伤害范围的影响", "展现领袖姿态", "获得骑射能力",
                "狼魂协同攻击", "命中小兵造成全额伤害", "手感优化", "优化技能释放速度", "优化施法后摇",
                "小幅优化释放手感", "优化强化普攻", "调整优化岩簇",
            ))

            if is_q_nerf and is_q_buff:
                n_up += 1
                n_down += 1
                n_qual += 1
                has_tradeoff_clause = True
                line_scores.append((ln[:25], 0.0, "tradeoff"))
            elif is_q_nerf:
                n_down += 1
                n_qual += 1
                net_rel -= 0.12
                line_scores.append((ln[:25], -0.12, "down"))
            elif is_q_buff:
                n_up += 1
                n_qual += 1
                w_q = 0.06 if ("手感" in ln or "后摇" in ln) else 0.12
                net_rel += w_q
                line_scores.append((ln[:25], w_q, "up"))

    net_round = round(net_rel, 4)

    if has_explicit_balance_text:
        direction = "平衡"
    elif has_rework_tag and n_up > n_down:
        direction = "增强"
    elif n_up > 0 and n_down == 0 and not has_tradeoff_clause:
        direction = "增强"
    elif n_down > 0 and n_up == 0 and not has_tradeoff_clause:
        direction = "削弱"
    elif (n_up > 0 and n_down == 0 and has_tradeoff_clause) or (n_down > 0 and n_up == 0 and has_tradeoff_clause):
        all_tradeoff = all(tag.startswith("tradeoff") or tag == "neutral" for _, _, tag in line_scores)
        if all_tradeoff:
            direction = "平衡"
        else:
            direction = "增强" if n_up > 0 else "削弱"
    elif n_up > 0 and n_down > 0:
        pos_vals = [v for _, v, _ in line_scores if v > 0]
        neg_vals = [abs(v) for _, v, _ in line_scores if v < 0]
        pos_sum = sum(pos_vals)
        neg_sum = sum(neg_vals)
        has_core_mech_tradeoff = (
            n_qual > 0
            and any(t == "down" for _, _, t in line_scores)
            and any(t == "up" for _, _, t in line_scores)
        )
        # 检查是否为跨维度属性置换（如移速层数 vs 技能伤害）
        up_contexts = [c for c, v, _ in line_scores if v > 0]
        down_contexts = [c for c, v, _ in line_scores if v < 0]
        both_pure_damage = (
            all("伤害" in c for c in up_contexts + down_contexts)
            and len(up_contexts) > 0
            and len(down_contexts) > 0
        )
        if has_core_mech_tradeoff and not (pos_sum > 3.5 * neg_sum and net_rel > 0.35):
            direction = "平衡"
        elif has_tradeoff_clause and abs(net_rel) < 0.40:
            direction = "平衡"
        elif pos_sum >= 3.0 * neg_sum and net_rel >= 0.15:
            direction = "增强"
        elif both_pure_damage and neg_sum >= 2.5 * pos_sum and net_rel <= -0.05:
            direction = "削弱"
        elif not both_pure_damage and neg_sum >= 4.0 * pos_sum and net_rel <= -0.35 and not any("层数" in c for c in down_contexts):
            direction = "削弱"
        else:
            direction = "平衡"
    else:
        direction = "平衡"

    return {
        "direction_calc": direction,
        "n_up": n_up,
        "n_down": n_down,
        "n_qual": n_qual,
        "net_rel": net_round,
    }


# ---------------------------------------------------------------- 主流程

def build_events(docs: list[dict], roster: set[str], alias: dict[str, str],
                 cache_dir: Path, verbose: bool) -> list[dict]:
    """两阶段构建正式服英雄调整事件表：
    阶段一：提取每个正式服公告的原始英雄改动段落，匹配生效日并去重合并为 raw_desc；
    阶段二：基于 raw_desc 调用 classify_from_description 判定增强/削弱/平衡。
    """
    img_map = build_image_hero_map(docs, cache_dir, roster, alias)
    parsed: list[dict] = []

    # --- 阶段一：抓取并提取原始描述 ---
    for doc in docs:
        detail = fetch_detail(doc["iNewsId"], cache_dir)
        title = (detail["title"] or doc["sTitle"]).strip()
        if not is_formal_server_title(title):
            continue
        publish = datetime.strptime(detail["time"] or doc["sIdxTime"], "%Y-%m-%d %H:%M:%S")
        doc_type = "balance_note" if "平衡性调整" in title else "update_notice"
        blocks = extract_hero_raw_blocks(
            detail["content"], roster, alias, doc_type, title_hint=title, img_map=img_map
        )
        heroes = list(blocks)
        parsed.append({
            "news_id": str(doc["iNewsId"]),
            "title": title,
            "publish": publish,
            "doc_type": doc_type,
            "heroes": heroes,
            "blocks": blocks,
            "label_title": parse_direction_label(title) if doc_type == "balance_note" else "",
            "named": title_heroes(title, roster, alias) if doc_type == "balance_note" else set(),
            "season": bool(SEASON_RE.search(title)),
            "eff": title_date(title, publish) if doc_type == "update_notice" else None,
        })

    # 平衡性调整公告 -> 生效日：匹配同周（允许次日早晨发布，即 -1 <= gap <= 4）英雄重叠最多的正式服版本更新公告
    notices = [d for d in parsed if d["doc_type"] == "update_notice" and d["eff"]]
    for note in (d for d in parsed if d["doc_type"] == "balance_note"):
        best, best_overlap = None, 0
        for notice in notices:
            gap = (notice["publish"].date() - note["publish"].date()).days
            if not (-1 <= gap <= 4):
                continue
            overlap = len(set(note["heroes"]) & set(notice["heroes"]))
            if overlap > best_overlap:
                best, best_overlap = notice, overlap
        note["eff"] = (
            best["eff"] if best and best_overlap else next_thursday(note["publish"].date())
        )

    # 按 (hero, effective_date) 去重合并原始描述
    raw_events: dict[tuple[str, str], dict] = {}
    labels: dict[tuple[str, str], str] = {}
    named_keys: set[tuple[str, str]] = set()

    for doc in parsed:
        if not doc["heroes"] or not doc["eff"]:
            continue
        eff_str = doc["eff"].isoformat()
        for hero in doc["heroes"]:
            key = (hero, eff_str)
            lines = doc["blocks"].get(hero, [])
            raw_desc = " | ".join(lines)
            if doc["label_title"]:
                labels.setdefault(key, doc["label_title"])
            if hero in doc["named"]:
                named_keys.add(key)

            rec = {
                "hero": hero,
                "effective_date": eff_str,
                "publish_time": doc["publish"].strftime("%Y-%m-%d %H:%M:%S"),
                "label_title": doc["label_title"],
                "title_named": int(hero in doc["named"]),
                "raw_lines": lines,
                "raw_desc": raw_desc,
                "doc_title": doc["title"],
                "news_id": doc["news_id"],
                "doc_type": doc["doc_type"],
                "is_test_server": 0,
                "is_season": int(doc["season"]),
                "n_heroes_in_doc": len(doc["heroes"]),
            }
            old = raw_events.get(key)
            # 同一生效日同一英雄在「版本更新公告」与「英雄平衡性调整」同时出现时，优先保留正文描述更完整的一条
            if old is None or len(rec["raw_desc"]) > len(old["raw_desc"]):
                raw_events[key] = rec

    # --- 阶段二：基于原始描述判断是增强/削弱/平衡 ---
    final_events: list[dict] = []
    for key, rec in raw_events.items():
        if not rec["label_title"] and key in labels:
            rec["label_title"] = labels[key]
        if key in named_keys:
            rec["title_named"] = 1

        is_rework_hero = bool(rec["title_named"] and rec["label_title"] == "玩法升级")
        ch = classify_from_description(rec["raw_lines"], is_rework_hero=is_rework_hero)
        rec["direction"] = ch["direction_calc"]
        rec["n_up"] = ch["n_up"]
        rec["n_down"] = ch["n_down"]
        rec["n_qual"] = ch["n_qual"]
        rec["net_rel"] = ch["net_rel"]
        final_events.append(rec)

    return sorted(final_events, key=lambda r: (r["effective_date"], r["hero"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--start", default="2026-01-09")
    ap.add_argument("--end", default="2026-11-12")
    ap.add_argument("--outdir", default="datas")
    ap.add_argument("--roster", default=None, help="CSV containing the hero roster column (defaults to latest Mode 5 CSV in csv/)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    outdir = Path(args.outdir)
    csv_dir, cache_dir = outdir / "csv", outdir / "raw_patch"
    csv_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    roster_path = Path(args.roster) if args.roster else None
    if roster_path is None:
        picks = sorted(csv_dir.glob("heroes_*_5.csv"))
        roster_path = picks[-1] if picks else None
    if roster_path is None or not roster_path.exists():
        print("Hero roster CSV not found; specify --roster or run crawl_herostats.py first.", file=sys.stderr)
        return 2
    roster, alias = load_roster(roster_path)
    if not args.quiet:
        print(f"Hero roster: {roster_path} ({len(roster)} heroes)", file=sys.stderr)

    docs = collect_docs(start, end, cache_dir, not args.quiet)
    events = build_events(docs, roster, alias, cache_dir, not args.quiet)
    events = [e for e in events if args.start <= e["effective_date"] <= args.end]

    target = outdir / "patch_events.csv"
    raw_target = outdir / "patch_raw_descriptions.csv"
    if target.exists() and not args.force:
        print(f"{target} already exists; pass --force to overwrite.", file=sys.stderr)
        return 1

    # Stage 1 output: raw formal-server descriptions
    with raw_target.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)

    # Stage 2 output: scored Buff / Nerf / Balance event table
    with target.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)

    if not args.quiet:
        from collections import Counter
        cnt = Counter(e["direction"] for e in events)
        print(
            f"Wrote raw descriptions {raw_target}: {len(events)} rows (formal server only)\n"
            f"Wrote patch events {target}: {len(events)} rows | "
            f"Buff={cnt['增强']}, Nerf={cnt['削弱']}, Balance={cnt['平衡']}, Unclassified={cnt['']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
