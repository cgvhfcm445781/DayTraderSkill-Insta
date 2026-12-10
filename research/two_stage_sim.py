#!/usr/bin/env python3
"""Two-stage simulation: first the Nikkei 225's next 20 sessions, then each stock on top of it.

    python3 research/two_stage_sim.py --data /home/user/jq_data

Stage 1, the index (Nikkei 225 ETF 1330, split-adjusted):
  situation at the close of day t: 20- and 5-session return, daily RSI(14), weekly RSI(14), close vs the
  13-week average, 20-session volatility, each as a z-score against the history known by then.
  The 40 most similar past days (whose 20-session outcome was known before t) give their real next-20-day
  index paths; 2,000 paths are drawn from them.
  Baseline: 2,000 paths drawn day by day from the index's own last 120 sessions (the Time Machine way).
Stage 2, each stock:
  beta and daily residuals from the last 120 sessions (stock return = alpha + beta x index + residual).
  Each index path becomes a stock path: beta x index day + a residual drawn from the stock's own 120 days
  (alpha left out: past alpha does not persist, research/SWING.md).
  Plan: buy the next open, stop 2 ATR(14) under, target 4 ATR over (2R), at most 20 sessions.
  -> p(target first), p(stop first), average R, for every stock in the universe.
Walk-forward, test days every 10th session from 2023-01. Questions:
  1 does stage 1 forecast the index (forecast vs real 20-session return)?
  2 does the two-stage forecast rank the stocks (top vs bottom fifth on the same day)?
  3 across days: when stage 1 is bullish, do the stocks do better (the timing part)?
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

HZ = 20
LOOK = 120
KIDX = 40
DRAWS = 2000
SPLIT = pd.Timestamp("2024-04-01")


def etf(data, code, idx):
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(data, "prices", "*.parquet"))))
    e = d[d.code == code].sort_values("date").set_index("date")
    f = e.AdjFactor.fillna(1)[::-1].cumprod()[::-1].shift(-1).fillna(1)
    return pd.DataFrame({k: e[k] * f for k in ("Open", "High", "Low", "Close")}).reindex(idx)


def index_features(x):
    c = x["Close"]
    r1 = c.pct_change()
    wk = lab.rsi(c.resample("W-FRI").last()).reindex(c.index, method="ffill")
    F = pd.DataFrame({"r20": c / c.shift(20) - 1, "r5": c / c.shift(5) - 1, "rsi": lab.rsi(c), "wrsi": wk,
                      "trend": c / lab.sma(c, 65) - 1, "vol": r1.rolling(20).std()})
    # z-score against the expanding history (no look-ahead)
    return (F - F.expanding(60).mean()) / F.expanding(60).std()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    a = ap.parse_args(argv)
    w, _ = lab.load(a.data)
    uni = lab.universe(w).values
    idx = w["Close"].index
    codes = list(w["Close"].columns)
    nk = etf(a.data, "13300", idx)
    nr = nk["Close"].pct_change().values                       # index daily returns
    ZF = index_features(nk).values
    O, H, L, C = (w[k].values for k in ("Open", "High", "Low", "Close"))
    pc = np.vstack([np.full(C.shape[1], np.nan), C[:-1]])
    R1 = C / pc - 1
    TR = np.fmax(H - L, np.fmax(abs(H - pc), abs(L - pc)))
    ATR = pd.DataFrame(TR).rolling(14).mean().values
    n = len(idx)
    rng = np.random.default_rng(19)
    test_days = [t for t in range(LOOK + 70, n - HZ - 1, 10) if idx[t] >= pd.Timestamp("2023-01-01")]
    idx_rows, rows = [], []
    for qi, t in enumerate(test_days):
        # ---- stage 1: index paths (daily returns over t+1 .. t+HZ, starting from the close of t)
        past = [p for p in range(80, t - HZ) if not np.isnan(ZF[p]).any()]
        Z = ZF[past]
        dist = np.sqrt(((Z - ZF[t]) ** 2).sum(1))
        nb = np.array(past)[np.argsort(dist)[:KIDX]]
        paths = np.stack([nr[p + 1:p + 1 + HZ] for p in nb])               # (K, HZ)
        ipath = paths[rng.integers(0, KIDX, DRAWS)]                         # analog paths
        base = nr[t - LOOK + 1:t + 1]
        bpath = base[rng.integers(0, LOOK, (DRAWS, HZ))]                    # Time Machine style
        real = nk["Close"].values[t + HZ] / nk["Close"].values[t] - 1
        idx_rows.append((idx[t], np.prod(1 + ipath, 1).mean() - 1, (np.prod(1 + ipath, 1) > 1).mean(),
                         np.prod(1 + bpath, 1).mean() - 1, real))
        # ---- stage 2: stocks
        X = nr[t - LOOK + 1:t + 1]
        for j in np.where(uni[t])[0]:
            y = R1[t - LOOK + 1:t + 1, j]
            ok = ~np.isnan(y) & ~np.isnan(X)
            if ok.sum() < LOOK * 0.9 or np.isnan(ATR[t, j]) or np.isnan(O[t + 1, j]):
                continue
            xb, yb = X[ok], y[ok]
            beta = np.cov(xb, yb)[0, 1] / xb.var(ddof=1)
            resid = yb - yb.mean() - beta * (xb - xb.mean())
            e = O[t + 1, j]
            risk = 2 * ATR[t, j]
            s, g = e - risk, e + 2 * risk
            res = {}
            for name, ip in (("two", ipath), ("plain", bpath)):
                sr = beta * ip + resid[rng.integers(0, len(resid), (DRAWS, HZ))]
                # day 1 starts from the entry (approximation: the next open = the close of t)
                cl = e * np.cumprod(1 + sr, 1)
                vol = np.abs(sr) * 0.6 + 0.004                                # intraday reach beyond the close
                hi, lo = cl * (1 + vol), cl * (1 - vol)
                hs = lo <= s
                hg = (hi >= g) & ~hs
                fs = np.where(hs.any(1), hs.argmax(1), HZ)
                fg = np.where(hg.any(1), hg.argmax(1), HZ)
                Rs = np.where(fg < fs, 2.0, np.where(fs < HZ, -1.0, (cl[:, -1] - e) / risk))
                res[name] = (Rs.mean(), (fg < fs).mean(), ((fs <= fg) & (fs < HZ)).mean())
            hh, ll, cc = H[t + 1:t + 1 + HZ, j], L[t + 1:t + 1 + HZ, j], C[t + 1:t + 1 + HZ, j]
            if np.isnan(cc).any():
                continue
            rs_, rg_ = ll <= s, (hh >= g) & ~(ll <= s)
            a_s = rs_.argmax() if rs_.any() else HZ
            a_g = rg_.argmax() if rg_.any() else HZ
            Rr = 2.0 if a_g < a_s else -1.0 if a_s < HZ else (cc[-1] - e) / risk
            rows.append((idx[t], codes[j], beta, *res["two"], *res["plain"], Rr, risk / e))
        if qi % 10 == 0:
            print("  %d / %d test days (%s), %d trades" % (qi, len(test_days), idx[t].date(), len(rows)),
                  file=sys.stderr)
    I = pd.DataFrame(idx_rows, columns=["date", "f_mean", "f_up", "b_mean", "real"])
    S = pd.DataFrame(rows, columns=["date", "code", "beta", "two_R", "two_pt", "two_ps", "plain_R", "plain_pt",
                                    "plain_ps", "R", "risk_pct"])
    os.makedirs(a.out, exist_ok=True)
    I.to_csv(os.path.join(a.out, "two_stage_index.csv"), index=False)
    S.to_csv(os.path.join(a.out, "two_stage_trades.csv.gz"), index=False)
    report(I, S)


def report(I, S):
    I["period"] = np.where(I.date < SPLIT, "IS", "OOS")
    print("stage 1, Nikkei 225 next 20 sessions (%d test days, every 10th session):" % len(I))
    for p, x in I.groupby("period"):
        print("  %s: corr(forecast, real) analog %+.2f, Time-Machine style %+.2f; real up when forecast up: %d/%d,"
              " when forecast down: %d/%d" % (
                  p, x.f_mean.corr(x.real), x.b_mean.corr(x.real), ((x.real > 0) & (x.f_mean > 0)).sum(),
                  (x.f_mean > 0).sum(), ((x.real > 0) & (x.f_mean <= 0)).sum(), (x.f_mean <= 0).sum()))
        for lo_, hi_ in ((-1, 0.5), (0.5, 0.6), (0.6, 2)):
            m = (x.f_up >= lo_) & (x.f_up < hi_)
            if m.any():
                print("     P(up) %.1f-%.1f: %d days, real index %+.2f%%" % (max(lo_, 0), min(hi_, 1), m.sum(),
                                                                         100 * x.real[m].mean()))
    S["period"] = np.where(S.date < SPLIT, "IS", "OOS")
    S["ret"] = S.R * S.risk_pct
    S["ex"] = S.ret - S.groupby("date").ret.transform("mean")
    for col in ("two_R", "plain_R"):
        S["q"] = S.groupby("date")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
        print("\nstage 2 ranking by %s (fifths within each day; ret and ex in %%, ex = vs the day's average):" % col)
        g = S.groupby(["period", "q"]).agg(n=("R", "size"), beta=("beta", "mean"), f_target=(col.replace("_R", "_pt"),
                                                                                           "mean"),
                                           a_target=("R", lambda x: (x == 2).mean()), R=("R", "mean"),
                                           ret=("ret", "mean"), ex=("ex", "mean"))
        g["ret"] *= 100
        g["ex"] *= 100
        print(g.round(3).to_string())
    # timing: the day's average stock result vs the stage 1 forecast
    D = S.groupby("date").agg(ret=("ret", "mean")).join(I.set_index("date"))
    for p, x in D.groupby("period"):
        up = x.f_mean > 0
        print("\ntiming %s: average stock result when the index forecast is up %+.2f%% (%d days), down %+.2f%% (%d)"
              % (p, 100 * x.ret[up].mean(), up.sum(), 100 * x.ret[~up].mean(), (~up).sum()))


if __name__ == "__main__":
    main()
