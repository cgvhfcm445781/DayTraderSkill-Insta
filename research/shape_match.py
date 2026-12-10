#!/usr/bin/env python3
"""moomoo-style "AI chart prediction": find past charts shaped like today's, across all stocks, and
read the future off what happened after them. Walk-forward on 5 years of J-Quants data.

    python3 research/shape_match.py --data /home/user/jq_data

Shape of a stock on day t: its last 20 closes as returns to day t's close, divided by its own 20-day
volatility (so the shape, not the size, is compared), sampled every other day (10 numbers), plus the
same for volume (5 numbers, log volume vs its 20-day average).
Neighbours: the 100 closest shapes among all stocks on past days (every 5th session) whose outcome was
already known on day t.
Forecast: the neighbours' average excess return over the next 3 sessions (as moomoo's AIチャートパターン)
and the next 20; also the share of neighbours that went up.
Test days: every 10th session from 2023-01. Fifths of the forecast on each test day vs what really
happened, excess over that day's average, before costs.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

K = 100
SPLIT = pd.Timestamp("2024-04-01")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    a = ap.parse_args(argv)
    w, _ = lab.load(a.data)
    uni = lab.universe(w).values
    idx = w["Close"].index
    C = w["Close"].values
    V = w["Volume"].values
    O = w["Open"].values
    n, m = C.shape
    lc = np.log(C)
    vol20 = pd.DataFrame(np.diff(lc, axis=0, prepend=np.nan)).rolling(20).std().values
    lv = np.log(np.where(V > 0, V, np.nan))
    lv20 = pd.DataFrame(lv).rolling(20).mean().values
    lags = list(range(19, 0, -2))                    # 19, 17, .., 1 sessions back
    vl = [4, 3, 2, 1, 0]

    def shape(t):
        x = [(lc[t - k] - lc[t]) / vol20[t] for k in lags] + [lv[t - k] - lv20[t] for k in vl]
        return np.stack(x, 1)                         # (stocks, 15)

    out = {}
    for h in (3, 20):
        r = np.full((n, m), np.nan)
        r[:n - h - 1] = C[h + 1:] / O[1:n - h] - 1    # buy the next open, sell the close h sessions later
        r = np.where(uni, r, np.nan)
        out[h] = r - np.nanmean(r, axis=1, keepdims=True)
    pool_days = list(range(30, n - 21, 5))
    test_days = [t for t in range(30, n - 21, 10) if idx[t] >= pd.Timestamp("2023-01-01")]
    S = {t: shape(t) for t in sorted(set(pool_days) | set(test_days))}
    rows = []
    for qi, t in enumerate(test_days):
        pd_ = [p for p in pool_days if p + 21 < t]
        X = np.concatenate([S[p] for p in pd_]).astype(np.float32)
        y3 = np.concatenate([out[3][p] for p in pd_])
        y20 = np.concatenate([out[20][p] for p in pd_])
        u = np.concatenate([uni[p] for p in pd_])
        ok = u & np.isfinite(X).all(1) & ~np.isnan(y20)
        X, y3, y20 = X[ok], y3[ok], y20[ok]
        Xt = S[t]
        okt = uni[t] & np.isfinite(Xt).all(1) & ~np.isnan(out[20][t])
        js = np.where(okt)[0]
        nn = NearestNeighbors(n_neighbors=K, algorithm="brute").fit(X)
        _, ind = nn.kneighbors(Xt[js].astype(np.float32))
        f3, f20 = y3[ind].mean(1), y20[ind].mean(1)
        up = (y20[ind] > 0).mean(1)
        for k, j in enumerate(js):
            rows.append((idx[t], j, f3[k], f20[k], up[k], out[3][t, j], out[20][t, j]))
        if qi % 10 == 0:
            print("  %d / %d (%s) pool %d" % (qi, len(test_days), idx[t].date(), len(X)), file=sys.stderr)
    d = pd.DataFrame(rows, columns=["date", "j", "f3", "f20", "p_up", "a3", "a20"])
    d["period"] = np.where(d.date < SPLIT, "IS", "OOS")
    for f, a_ in (("f3", "a3"), ("f20", "a20")):
        d["q"] = d.groupby("date")[f].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
        g = d.groupby(["period", "q"]).agg(n=(a_, "size"), forecast=(f, "mean"), actual=(a_, "mean"))
        print("\nforecast %s (excess %%, before costs):" % f)
        print((g * [1, 100, 100]).round(3).to_string())
        sp = d.groupby(["period", "date"]).apply(lambda x: x[x.q == 4][a_].mean() - x[x.q == 0][a_].mean())
        for p, s in sp.groupby(level=0):
            print("  %s top-bottom %+.3f%% per test day, t %+.1f, positive %d/%d" % (
                p, 100 * s.mean(), s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), (s > 0).sum(), len(s)))
    x = d[d.period == "OOS"]
    print("\nOOS rank corr forecast vs actual: 3d %+.3f, 20d %+.3f" % (
        x.f3.rank().corr(x.a3.rank()), x.f20.rank().corr(x.a20.rank())))


if __name__ == "__main__":
    main()
