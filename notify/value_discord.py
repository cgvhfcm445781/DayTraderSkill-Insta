#!/usr/bin/env python3
"""Sends the month's trades of the value rule (research/LOSE_LESS.md) to Discord.

    DISCORD_WEBHOOK_URL=... JQUANTS_API_KEY=... python3 notify/value_discord.py [--budget 3000000]

Runs after the close, once J-Quants has the day's prices (about 16:30 JST). On the first trading session of a
month (J-Quants' trading calendar) it:
  1. downloads from J-Quants the listing, the last 14 months of results (statements) and two years of daily
     prices (one request per day, every stock; split-adjusted, dividends not included),
  2. picks the 30 stocks (value_pick.py: TOPIX 500, 15 defensive + 15 other, at most 4 per sector),
     both today and at the start of last month,
  3. posts to Discord what to sell, what to buy (at tomorrow's open) and what to keep, the shares for your
     budget, and how much the 30 stocks could lose (simulation from the two years; replayed crashes, with
     ten years of Yahoo prices for the 30 stocks, since J-Quants' plan starts in December 2021).
On any other day it does nothing (use --force to send anyway, --dry-run to print instead of sending).

Nothing is written to the repository and the downloaded data stays in a temporary folder: J-Quants data may
not be redistributed. The log only says what was done, never the picks (the logs of a public repository are
public).
"""

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import time
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "research"))
from fetch_jquants import get  # noqa: E402
from fetch_yahoo import download  # noqa: E402
from value10y import load_panel  # noqa: E402
from value_pick import CRASHES, DEFENSIVE, pick, simulate  # noqa: E402

JST = dt.timezone(dt.timedelta(hours=9))
LISTED = ["0111", "0112", "0113"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def sessions(lo, hi):
    """Trading days between two dates (J-Quants' calendar)."""
    cal = get("/markets/calendar", **{"from": lo.strftime("%Y%m%d"), "to": hi.strftime("%Y%m%d")})
    return [dt.date.fromisoformat(r["Date"]) for r in cal if r["HolDiv"] != "0"]


def first_session_today(today):
    """True when today is the first trading session of its month."""
    days = sessions(today.replace(day=1), today)
    return bool(days) and days[0] == today


HISTORY = os.path.join(HERE, "history.json")
TOPIX_ETF = "13060"


def load_history():
    if os.path.exists(HISTORY):
        return json.load(open(HISTORY, encoding="utf-8"))
    return {"trades": []}


def save_history(h):
    with open(HISTORY, "w", encoding="utf-8") as fh:
        json.dump(h, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def fetch(folder, today, months=14, since=None):
    m = pd.DataFrame(get("/equities/master"))
    m = m[m["Mkt"].isin(LISTED) & (m["S17"] != "99")]
    m.to_parquet(os.path.join(folder, "master.parquet"), index=False)
    log("listing: %d stocks" % len(m))
    rows = []
    d = today - dt.timedelta(days=int(months * 30.5))
    while d <= today:
        if d.weekday() < 5:
            rows += get("/fins/summary", date=d.strftime("%Y%m%d"))
            time.sleep(0.2)
        d += dt.timedelta(days=1)
    f = pd.DataFrame(rows)
    f.to_parquet(os.path.join(folder, "fin_summary.parquet"), index=False)
    log("statements: %d" % len(f))
    codes = set(m["Code"].astype(str)) | {TOPIX_ETF}
    parts = []
    start = today - dt.timedelta(days=760)
    if since and since - dt.timedelta(days=7) < start:
        start = since - dt.timedelta(days=7)
    for d in sessions(start, today):
        r = get("/equities/bars/daily", date=d.strftime("%Y%m%d"))
        if r:
            parts.append(pd.DataFrame(r))
    px = pd.concat(parts, ignore_index=True)
    px = px[px["Code"].astype(str).isin(codes)]
    num = lambda c: pd.to_numeric(px[c], errors="coerce")  # noqa: E731
    adj = num("AdjFactor").fillna(1.0)
    # the same columns as the Yahoo files: prices and volume on today's share basis, splits on their day
    px = pd.DataFrame({"date": pd.to_datetime(px["Date"]), "code": px["Code"].astype(str),
                       "Open": num("AdjO"), "High": num("AdjH"), "Low": num("AdjL"), "Close": num("AdjC"),
                       "AdjClose": num("AdjC"), "Volume": num("AdjVo"), "Dividends": 0.0,
                       "Splits": np.where(adj != 1.0, 1.0 / adj, 0.0)}).dropna(subset=["Close"])
    for y, g in px.groupby(px.date.dt.year):
        g.to_parquet(os.path.join(folder, "yf_%d.parquet" % y), index=False)
    log("prices: %d stocks, %d sessions, last day %s" % (px.code.nunique(), px.date.nunique(),
                                                        px.date.max().date()))


def yen(x):
    return "{:,.0f}円".format(x)


def track_record(P, trades, budget):
    """What following every notification would have made: buy each list at the open after its decision day,
    sell at the open after the next decision day (or value at the latest close). Equal amounts; split-adjusted
    prices; no dividends, fees or taxes."""
    idx, O, C = P["idx"], P["O"], P["C"]
    rows = []
    for i, tr in enumerate(trades):
        d = pd.Timestamp(tr["decided"])
        b = idx.searchsorted(d, side="right")              # the session after the decision
        if b >= len(idx):
            continue
        nxt = trades[i + 1] if i + 1 < len(trades) else None
        e = idx.searchsorted(pd.Timestamp(nxt["decided"]), side="right") if nxt else None
        open_end = e is not None and e < len(idx)

        def ret(cols):
            cols = [c for c in cols if c in O.columns]
            start = O.iloc[b][cols]
            end = O.iloc[e][cols] if open_end else C.iloc[-1][cols]
            end = end.fillna(C.iloc[:(e if open_end else len(idx))][cols].ffill().iloc[-1])
            return float((end / start - 1).mean())
        r = ret(tr["picks"])
        m = ret([TOPIX_ETF]) if TOPIX_ETF in O.columns else float("nan")
        rows.append((idx[b].date(), (idx[e].date() if open_end else None), r, m))
    if not rows:
        return None
    lines = ["📈 **通知どおりに売買した場合の実績**（%s の寄り付きから）" % rows[0][0]]
    tot, tm = 1.0, 1.0
    for s0, s1, r, m in rows:
        tot *= 1 + r
        tm *= 1 + m
        lines.append("%s〜%s　%+.1f%%（TOPIX %+.1f%%）%s" % (
            s0.strftime("%Y/%m/%d"), s1.strftime("%m/%d") if s1 else "今日", 100 * r, 100 * m,
            "" if s1 else "　保有中"))
    lines.append("**累計 %+.1f%%**（同じ期間のTOPIX %+.1f%%、差 %+.1f%%）" % (
        100 * (tot - 1), 100 * (tm - 1), 100 * (tot - tm)))
    if budget:
        lines.append("予算%sなら %s（{:+,.0f}円）".format(budget * (tot - 1)) % (yen(budget), yen(budget * tot)))
    lines.append("※株価の値上がりだけ。配当・手数料・税金は含みません。")
    return "\n".join(lines)


def compose(P, budget, trades=()):
    idx, C, AC = P["idx"], P["C"], P["AC"]
    t = len(idx) - 1
    firsts = [i for i in range(1, len(idx)) if idx[i].month != idx[i - 1].month]
    prev = [i for i in firsts if i < t]
    t_prev = prev[-1] if prev else None
    now = pick(P, t)
    if len(now) < 20:
        raise SystemExit("only %d stocks could be picked on %s: the downloaded data looks incomplete" % (
            len(now), idx[t].date()))
    before = list(trades[-1]["picks"]) if trades else (pick(P, t_prev) if t_prev is not None else [])
    names, master = P["names"], P["master"]
    sec = dict(zip(master.Code.astype(str), master.S17Nm))
    buy = [c for c in now if c not in before]
    sell = [c for c in before if c not in now]
    keep = [c for c in now if c in before]
    each = budget / len(now) if budget else 0

    def line(c, with_size):
        p = C.iloc[t][c]
        ep, bp, dy = P["ep"].iloc[t][c], P["bp"].iloc[t][c], P["dy"].iloc[t][c]
        s = "%s %s（%s%s）%s" % (c[:4], names.get(c, ""), sec.get(c, ""), "・守り" if sec.get(c) in DEFENSIVE else "",
                               yen(p))
        val = []
        if ep and ep > 0:
            val.append("PER %.1f" % (1 / ep))
        if bp and bp > 0:
            val.append("PBR %.2f" % (1 / bp))
        if dy == dy:
            val.append("配当 %.1f%%" % (100 * dy))
        s += "  " + " ".join(val)
        if with_size and each:
            lots = int(each // (p * 100))
            if lots:
                s += "\n　→ %d株（%s）" % (lots * 100, yen(lots * 100 * p))
            else:
                s += "\n　→ 100株で%s（1銘柄の予算%sを超える。単元未満株なら%d株）" % (
                    yen(100 * p), yen(each), int(each // p))
        return s

    nxt = (idx[t] + pd.offsets.BDay(1)).date()
    head = "📊 **割安株ルール %d年%d月の入れ替え**\n%s の引けで判定 → **%s の寄り付き**で売買\n" % (
        idx[t].year, idx[t].month, idx[t].date(), nxt)
    if budget:
        head += "予算 %s ÷ 30銘柄 = 1銘柄 %s\n" % (yen(budget), yen(each))
    parts = [head]
    parts.append("🔴 **売る（%d）**\n" % len(sell) + ("\n".join("%s %s" % (c[:4], names.get(c, "")) for c in sell)
                                                   or "なし"))
    parts.append("🟢 **買う（%d）**\n" % len(buy) + ("\n".join(line(c, True) for c in buy) or "なし"))
    parts.append("⚪ **持ち続ける（%d）**\n" % len(keep) + ("、".join("%s %s" % (c[:4], names.get(c, ""))
                                                             for c in keep) or "なし"))
    if not before:
        parts.append("（先月分が計算できなかったので、全部を「買う」にしています）")
    ret = AC.pct_change()
    port = simulate(ret.iloc[max(1, t - 499):t + 1], now)
    worst, worst_name = 0.0, ""
    hist = AC
    try:                                    # ten years for the 30 stocks, to replay the older crashes too
        h = download([c[:4] for c in now], period="10y", log=open(os.devnull, "w"))
        hist = h.pivot(index="date", columns="code", values="AdjClose")
    except Exception as e:                  # noqa: BLE001
        log("ten-year prices not available (%s): replaying the crashes inside two years only" % e)
    for lo, hi, name in CRASHES:
        seg = hist.loc[lo:hi, [c for c in now if c in hist.columns]]
        if len(seg) > 1:
            r = (seg.iloc[-1] / seg.iloc[0] - 1).dropna()
            if len(r) and r.mean() < worst:
                worst, worst_name = r.mean(), name
    risk = "⚠️ **次の1か月のリスク**（30銘柄の過去2年の値動きから1万通り）\n"
    risk += "中央値 %+.1f%%、20回に1回は %+.1f%% 以下、100回に1回は %+.1f%% 以下\n" % (
        100 * np.median(port), 100 * np.quantile(port, 0.05), 100 * np.quantile(port, 0.01))
    if worst_name:
        risk += "過去の暴落の再現で最悪 %+.1f%%（%s）\n" % (100 * worst, worst_name)
    if budget:
        risk += "予算%sなら、20回に1回は %s 以上の損、暴落なら %s ほどの損\n" % (
            yen(budget), yen(-budget * np.quantile(port, 0.05)), yen(-budget * worst))
    risk += "※勝ち負けの予想ではなく、損の大きさの目安です。耐えられる金額だけ投資してください。"
    parts.append(risk)
    return parts, now


def chunks(parts, limit=1900):
    out, cur = [], ""
    for p in parts:
        for piece in [p[i:i + limit] for i in range(0, len(p), limit)]:
            if len(cur) + len(piece) + 2 > limit:
                out.append(cur)
                cur = ""
            cur += piece + "\n\n"
    if cur.strip():
        out.append(cur)
    return out


def post(url, text):
    req = urllib.request.Request(url, data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "value-notify"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30):
                return
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            raise SystemExit("Discord answered HTTP %d" % e.code)
    raise SystemExit("Discord kept refusing (rate limit)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=float(os.environ.get("BUDGET") or 0))
    ap.add_argument("--force", action="store_true", help="send even if today is not the month's first session")
    ap.add_argument("--dry-run", action="store_true", help="print the message instead of sending it")
    ap.add_argument("--data", help="use this folder (yf_*.parquet, fin_summary, master) instead of downloading")
    ap.add_argument("--keep", help="download into this folder and keep it (for checking; never commit it)")
    a = ap.parse_args(argv)
    today = dt.datetime.now(JST).date()
    if not a.force and not first_session_today(today):
        log("%s is not the first trading session of the month: nothing to send" % today)
        return
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url and not a.dry_run:
        raise SystemExit("DISCORD_WEBHOOK_URL is not set")
    with tempfile.TemporaryDirectory() as tmp:
        folder = a.data or a.keep or tmp
        if a.keep:
            os.makedirs(a.keep, exist_ok=True)
        hist = load_history()
        since = dt.date.fromisoformat(hist["trades"][0]["decided"]) if hist["trades"] else None
        if not a.data:
            fetch(folder, today, since=since)
        if not a.force:
            last = max(pd.read_parquet(f, columns=["date"]).date.max()
                       for f in __import__("glob").glob(os.path.join(folder, "yf_*.parquet")))
            if last.date() != today:
                raise SystemExit("J-Quants does not have today's prices yet: run it again later")
        P = load_panel(folder, folder)
        trades = hist["trades"]
        decided = P["idx"][-1].date().isoformat()
        past = [tr for tr in trades if tr["decided"] < decided]
        parts, now = compose(P, a.budget, past)
        if not a.force or not trades:                         # a scheduled run, or the very first one
            trades = past + [{"decided": decided, "picks": now}]
        record = track_record(P, trades, a.budget)
        msgs = chunks(parts + ([record] if record else []))
    if a.dry_run:
        print("\n----\n".join(msgs))
        return
    if trades != hist["trades"]:
        hist["trades"] = trades
        save_history(hist)
        log("history: %d notification(s) recorded" % len(trades))
    for m in msgs:
        post(url, m)
        time.sleep(1)
    log("sent %d message(s) to Discord" % len(msgs))


if __name__ == "__main__":
    main()
