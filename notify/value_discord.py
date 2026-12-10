#!/usr/bin/env python3
"""Sends the month's trades of the value rule (research/LOSE_LESS.md) to Discord.

    DISCORD_WEBHOOK_URL=... JQUANTS_API_KEY=... python3 notify/value_discord.py [--budget 3000000]

Runs in the evening, after the close (Yahoo needs a few hours to have every stock's day). On the first trading session of a month it:
  1. downloads the J-Quants listing and the last 14 months of results (statements),
     and two years of daily prices from Yahoo Finance,
  2. picks the 30 stocks (value_pick.py: TOPIX 500, 15 defensive + 15 other, at most 4 per sector),
     both today and at the start of last month,
  3. posts to Discord what to sell, what to buy (at tomorrow's open) and what to keep, the shares for your
     budget, and how much the 30 stocks could lose (simulation and replayed crashes).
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


def first_session_today(today):
    """True when today is a trading session and the first of its month (TOPIX ETF bars from Yahoo)."""
    import yfinance as yf
    h = yf.download("1306.T", period="1mo", progress=False, auto_adjust=False)
    days = [d.date() for d in pd.to_datetime(h.index)]
    if not days or days[-1] != today:
        return False
    return len(days) < 2 or days[-2].month != today.month


def fetch(folder, today, months=14):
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
    px = download(sorted(c[:4] for c in m["Code"].astype(str)), period="2y", log=open(os.devnull, "w"))
    px = complete_days(px)
    for y, g in px.groupby(px.date.dt.year):
        g.to_parquet(os.path.join(folder, "yf_%d.parquet" % y), index=False)
    log("prices: %d stocks, last day %s" % (px.code.nunique(), px.date.max().date()))


def complete_days(px):
    """Drops trailing days that Yahoo has for only part of the stocks (run during the session, or before
    Yahoo has updated after the close): picking on them would leave most stocks out."""
    n = px.groupby("date").size()
    full = n.rolling(5, min_periods=1).median().shift(1)
    while len(n) > 1 and n.iloc[-1] < 0.8 * full.iloc[-1]:
        log("%s has prices for only %d stocks: using %s instead" % (n.index[-1].date(), n.iloc[-1], n.index[-2].date()))
        px = px[px.date < n.index[-1]]
        n, full = n.iloc[:-1], full.iloc[:-1]
    return px


def yen(x):
    return "{:,.0f}円".format(x)


def compose(P, budget):
    idx, C, AC = P["idx"], P["C"], P["AC"]
    t = len(idx) - 1
    firsts = [i for i in range(1, len(idx)) if idx[i].month != idx[i - 1].month]
    prev = [i for i in firsts if i < t]
    t_prev = prev[-1] if prev else None
    now = pick(P, t)
    if len(now) < 20:
        raise SystemExit("only %d stocks could be picked on %s: the downloaded data looks incomplete" % (
            len(now), idx[t].date()))
    before = pick(P, t_prev) if t_prev is not None else []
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
    risk += "真ん中 %+.1f%%、20回に1回は %+.1f%% 以下、100回に1回は %+.1f%% 以下\n" % (
        100 * np.median(port), 100 * np.quantile(port, 0.05), 100 * np.quantile(port, 0.01))
    if worst_name:
        risk += "過去の暴落の再現で最悪 %+.1f%%（%s）\n" % (100 * worst, worst_name)
    if budget:
        risk += "予算%sなら、20回に1回は %s 以上の損、暴落なら %s ほどの損\n" % (
            yen(budget), yen(-budget * np.quantile(port, 0.05)), yen(-budget * worst))
    risk += "※勝ち負けの予想ではなく、損の大きさの目安です。耐えられる金額だけ投資してください。"
    parts.append(risk)
    return parts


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
        if not a.data:
            fetch(folder, today)
        if not a.force:
            last = max(pd.read_parquet(f, columns=["date"]).date.max()
                       for f in __import__("glob").glob(os.path.join(folder, "yf_*.parquet")))
            if last.date() != today:
                raise SystemExit("Yahoo does not have today's prices for most stocks yet: run it again later")
        P = load_panel(folder, folder)
        msgs = chunks(compose(P, a.budget))
    if a.dry_run:
        print("\n----\n".join(msgs))
        return
    for m in msgs:
        post(url, m)
        time.sleep(1)
    log("sent %d message(s) to Discord" % len(msgs))


if __name__ == "__main__":
    main()
