#!/usr/bin/env python3
"""This month's picks for the value screen that loses less, with a risk simulation.

    python3 research/value_pick.py [--budget 3000000]

The rule (research/LOSE_LESS.md):
  stocks: TOPIX 500 (TOPIX Core30, Large70, Mid400), price 100 yen+, 20-day trading value 100 million yen+
  score:  average rank of earnings yield (forecast EPS / price), book / price and forecast dividend yield
  picks:  the 15 cheapest in defensive sectors (電気・ガス, 食品, 小売, 運輸・物流, 商社・卸売, 医薬品,
          情報通信・サービスその他) and the 15 cheapest in the other sectors, at most 4 from one sector;
          equal amounts
  timing: buy at the open after the first session of the month, hold until the next month's buy

The simulation: 10,000 possible next 20 sessions for these 30 stocks, built from 5-day blocks of their own
daily moves over the last two years (the same days for every stock, so they move together as they did).
It does not say whether the month will be up or down (it could not, in the 2018-2026 test); it says how much
can be lost, and so how much to invest. Past crashes are replayed on the same stocks as a second check,
because the simulation underestimated the worst crashes (2018-10, 2018-12, 2020-02).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from value10y import load_panel  # noqa: E402

DEFENSIVE = {"電気・ガス", "食品", "小売", "運輸・物流", "商社・卸売", "医薬品", "情報通信・サービスその他"}
CRASHES = [("2018-10-01", "2018-10-29", "2018年10月 米金利上昇"), ("2018-12-03", "2018-12-25", "2018年12月 米中摩擦"),
           ("2020-02-20", "2020-03-19", "2020年2〜3月 コロナ"), ("2024-07-11", "2024-08-05", "2024年8月 円高・急落"),
           ("2025-03-26", "2025-04-07", "2025年4月 米関税")]


def pick(P, t, n_def=15, n_other=15, cap=4):
    """The cheapest n_def defensive and n_other other TOPIX 500 stocks, at most `cap` from one sector."""
    score, uni, big, master = P["score"], P["uni"], P["big"], P["master"]
    secn = dict(zip(master.Code.astype(str), master.S17Nm))
    s = score.iloc[t][uni.iloc[t]].dropna()
    s = s[s.index.isin(set(big[big].index))].sort_values(ascending=False)

    def take(cands, k):
        out, cnt = [], {}
        for c in cands:
            g = secn.get(c)
            if cnt.get(g, 0) < cap:
                out.append(c)
                cnt[g] = cnt.get(g, 0) + 1
            if len(out) == k:
                break
        return out
    d = [c for c in s.index if secn.get(c) in DEFENSIVE]
    o = [c for c in s.index if secn.get(c) not in DEFENSIVE]
    return take(d, n_def) + take(o, n_other)


def simulate(ret, codes, sims=10000, days=20, block=5, seed=0):
    hist = ret[codes].fillna(0).values
    rng = np.random.default_rng(seed)
    nb = -(-days // block)
    starts = rng.integers(0, len(hist) - block, size=(sims, nb))
    paths = np.stack([np.concatenate([hist[s:s + block] for s in row])[:days] for row in starts])
    return np.prod(1 + paths, axis=1).mean(axis=1) - 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--yf", default="/home/user/yf_data")
    ap.add_argument("--jq", default="/home/user/jq_data")
    ap.add_argument("--budget", type=float, default=0, help="yen to invest, to show the risk in yen")
    ap.add_argument("--date", help="pick as of this session (default: the latest with a score)")
    a = ap.parse_args(argv)
    P = load_panel(a.yf, a.jq)
    idx, C, AC = P["idx"], P["C"], P["AC"]
    ok = P["score"].notna().sum(axis=1) > 500
    t = idx.get_indexer([pd.Timestamp(a.date)], method="pad")[0] if a.date else int(np.where(ok)[0][-1])
    codes = pick(P, t)
    secn = dict(zip(P["master"].Code.astype(str), P["master"].S17Nm))
    print("picks as of %s (buy at the next open, equal amounts):" % idx[t].date())
    for i, c in enumerate(codes):
        tag = "守り" if secn.get(c) in DEFENSIVE else "その他"
        print("  %2d %s %-24s %-14s %s %8.0f円  PER %5.1f  PBR %4.2f  配当 %4.1f%%" % (
            i + 1, c[:4], P["names"].get(c, "")[:24], secn.get(c, ""), tag, C.iloc[t][c],
            1 / P["ep"].iloc[t][c] if P["ep"].iloc[t][c] > 0 else np.nan,
            1 / P["bp"].iloc[t][c] if P["bp"].iloc[t][c] > 0 else np.nan, 100 * P["dy"].iloc[t][c]))
    ret = AC.pct_change()
    port = simulate(ret.iloc[max(1, t - 499):t + 1], codes)
    q = lambda p: np.quantile(port, p)  # noqa: E731
    print("\nnext 20 sessions, 10,000 simulations from these stocks' last two years:")
    print("  median %+.1f%%; loss in %.0f%% of runs; 1 month in 20: %+.1f%% or worse; 1 in 100: %+.1f%% or worse" % (
        100 * np.median(port), 100 * (port < 0).mean(), 100 * q(0.05), 100 * q(0.01)))
    print("  (the chance of a loss is not a forecast: from 2018 to 2026 it did not tell the bad months from the good)")
    print("\nthe same 30 stocks through past crashes:")
    worst = 0.0
    for lo, hi, name in CRASHES:
        seg = AC.loc[lo:hi, codes]
        r = (seg.iloc[-1] / seg.iloc[0] - 1).dropna()
        if len(r):
            worst = min(worst, r.mean())
            print("  %-26s %+6.1f%%  (%d of 30 stocks had prices)" % (name, 100 * r.mean(), len(r)))
    if a.budget:
        print("\nwith %.0f yen: 1 month in 20 loses %.0f yen or more; the worst crash replayed loses %.0f yen" % (
            a.budget, -a.budget * q(0.05), -a.budget * worst))
        print("  invest only an amount whose crash loss you can sit through without selling.")


if __name__ == "__main__":
    main()
