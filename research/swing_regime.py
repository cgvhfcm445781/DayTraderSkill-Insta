#!/usr/bin/env python3
"""The market-selloff ("dip regime") checks behind research/SWING.md.

    python3 research/swing_regime.py --data /home/user/jq_data

1. TOPIX ETF (1306): every time its 20-session return falls below -5 % (one trade per 20 sessions, so
   trades do not overlap), buy the next open and sell at the close 20 sessions later.
2. Equal-weighted market below -5 % over 20 sessions: buy the 20 % of stocks furthest below their
   25-day average, same timing; compare with buying every stock.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402
import swing as s  # noqa: E402


def topix(data):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(data, "prices", "*.parquet"))))
    e = df[df.code == "13060"].sort_values("date").set_index("date")
    f = e.AdjFactor.fillna(1)[::-1].cumprod()[::-1].shift(-1).fillna(1)
    c, o = e.Close * f, e.Open * f
    r20 = c / c.shift(20) - 1
    rows, last = [], None
    for i in range(len(c) - 21):
        if r20.iloc[i] < -0.05 and (last is None or i - last >= 20):
            last = i
            rows.append((c.index[i].date(), r20.iloc[i], c.iloc[i + 20] / o.iloc[i + 1] - 1))
    print("TOPIX ETF: 20-session fall over 5% -> buy next open, hold 20 sessions")
    for d, r, x in rows:
        print("  %s  fell %+.1f%%  then %+.2f%%" % (d, 100 * r, 100 * x))
    x = np.array([r[2] for r in rows])
    anyday = (c.shift(-20) / o.shift(-1) - 1).dropna()
    print("  %d trades, average %+.2f%%, %d up; any day %+.2f%%\n" % (len(x), 100 * x.mean(), (x > 0).sum(),
                                                                    100 * anyday.mean()))


def stocks(data):
    w, _ = lab.load(data)
    uni = lab.universe(w)
    bins, _ = s.features(w, uni)
    T = s.targets(w, uni)
    idx, c = w["Close"].index, w["Close"]
    dev25 = (c / lab.sma(c, 25) - 1).where(uni)
    mk = bins["mkt20"].max(axis=1)
    X, R = T[20]
    rows, last = [], None
    for i, d in enumerate(idx):
        if mk[i] != 1 or i >= len(idx) - 21 or (last is not None and i - last < 20):
            continue
        last = i
        dv = dev25.iloc[i]
        sel = (dv <= dv.quantile(0.2)).values & ~np.isnan(R[i])
        allm = uni.values[i] & ~np.isnan(R[i])
        rows.append((d.date(), np.nanmean(R[i][sel]), np.nanmean(R[i][allm]), np.nanmean(X[i][sel])))
    print("Equal-weighted market down 5%+ in 20 sessions -> 20% furthest below the 25-day average, 20 sessions")
    for d, a, b, e in rows:
        print("  %s  picks %+.2f%%  all stocks %+.2f%%  picks vs market %+.2f%%" % (d, 100 * a, 100 * b, 100 * e))
    ex = np.array([r[3] for r in rows])
    print("  %d episodes: picks %+.2f%%, all %+.2f%%, picks beat the market %d times" % (
        len(rows), 100 * np.mean([r[1] for r in rows]), 100 * np.mean([r[2] for r in rows]), (ex > 0).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    a = ap.parse_args()
    topix(a.data)
    stocks(a.data)
