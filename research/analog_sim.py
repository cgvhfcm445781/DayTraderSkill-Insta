#!/usr/bin/env python3
"""Daily-bar simulation conditioned on the situation: weekly trend, RSI, margin balance, market.

    python3 research/analog_sim.py --data /home/user/jq_data

The Time Machine draws tomorrow from the stock's own recent bars, whatever the situation. Here the
next 20 sessions are drawn from past situations that looked like today's ("analogs"), across all stocks:

Situation at the close of day t (each turned into its percentile among that day's stocks, 0..1):
  higher timeframe  w_trend   close vs the 13-week average (65 sessions)
                    w_slope   the 13-week average vs 4 weeks earlier
                    w_rsi     RSI(14) on weekly closes
  daily             d_rsi     RSI(14)
                    dev25     close vs the 25-day average
                    vola      ATR(14) / price
  margin (信用)     m_ratio   long margin / short margin (信用倍率), log
                    m_days    long margin / 20-day average volume (days of buying to unwind)
                    m_chg     long margin vs 4 weeks earlier
                    (weekly data as of Friday, used from the next Wednesday; older than 3 weeks = missing)
  market            mkt20     TOPIX ETF (1306) over 20 sessions (raw, not a percentile)
Plan: buy the next open; stop 2 ATR under it, target 4 ATR over it (2R); at most 20 sessions.
Simulation: for a stock on day t, the 300 nearest past situations (equal-weight distance over the features)
among all stocks on dates whose 20-session outcome was complete before t; 10,000 draws from their real
paths -> p(target first), p(stop first), average R. Walk-forward: the pool only grows with time.
Test days: every 10th session from 2023-01 (in-sample to 2024-03, out-of-sample after).
Baselines: the plain Time Machine idea (research/timemachine_swing.py) and each feature on its own.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

HZ = 20
K = 300
DRAWS = 10000
FEATS = ["w_trend", "w_slope", "w_rsi", "d_rsi", "dev25", "vola", "m_ratio", "m_days", "m_chg", "mkt20"]
SPLIT = pd.Timestamp("2024-04-01")


def weekly_rsi(c):
    """RSI(14) on weekly (Friday) closes; each day gets the latest finished week's value."""
    r = lab.rsi(c.resample("W-FRI").last())
    return r.reindex(c.index, method="ffill")


def margin_features(data, idx, codes, vol20):
    m = pd.read_parquet(os.path.join(data, "margin.parquet"))
    m["Code"] = m["Code"].astype(str)
    m = m[m["Code"].isin(set(codes))]
    m["avail"] = pd.to_datetime(m["Date"]) + pd.Timedelta(days=5)          # Friday data, out on Tuesday evening
    long_ = m.pivot_table(index="avail", columns="Code", values="LongVol", aggfunc="last")
    short = m.pivot_table(index="avail", columns="Code", values="ShrtVol", aggfunc="last")
    asof = pd.Series(long_.index, index=long_.index).reindex(idx, method="ffill")
    stale = (pd.Series(idx, index=idx) - asof).dt.days > 21
    L = long_.reindex(idx, method="ffill").reindex(columns=codes)
    S = short.reindex(idx, method="ffill").reindex(columns=codes)
    L4 = long_.shift(4).reindex(idx, method="ffill").reindex(columns=codes)
    out = {"m_ratio": np.log((L + 1) / (S + 1)), "m_days": L / vol20, "m_chg": L / L4.replace(0, np.nan) - 1}
    return {k: v.mask(stale, np.nan) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    a = ap.parse_args(argv)
    w, _ = lab.load(a.data)
    uni = lab.universe(w)
    idx = w["Close"].index
    codes = list(w["Close"].columns)
    o, h, l, c, v = (w[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    pc = c.shift(1)
    tr = np.fmax(h - l, np.fmax((h - pc).abs(), (l - pc).abs()))
    atr = tr.rolling(14).mean()
    ma65 = lab.sma(c, 65)
    raw = {
        "w_trend": c / ma65 - 1, "w_slope": ma65 / ma65.shift(20) - 1,
        "w_rsi": weekly_rsi(c), "d_rsi": lab.rsi(c), "dev25": c / lab.sma(c, 25) - 1, "vola": atr / c,
    }
    raw.update(margin_features(a.data, idx, codes, lab.sma(v, 20)))
    feat = {k: x.where(uni).rank(axis=1, pct=True) for k, x in raw.items()}
    # the market: TOPIX ETF 20-session return, as a percentile of its own history up to then (no look-ahead)
    etf = w["Close"]["13060"] if "13060" in codes else None
    if etf is None:
        prices = pd.concat(pd.read_parquet(f) for f in sorted(
            __import__("glob").glob(os.path.join(a.data, "prices", "*.parquet"))))
        e = prices[prices.code == "13060"].sort_values("date").set_index("date")
        f = e.AdjFactor.fillna(1)[::-1].cumprod()[::-1].shift(-1).fillna(1)
        etf = (e.Close * f).reindex(idx)
    m20 = etf / etf.shift(20) - 1
    mk = m20.expanding(60).apply(lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True)
    feat["mkt20"] = pd.DataFrame(np.repeat(mk.values[:, None], len(codes), 1), index=idx, columns=codes)

    # outcome of the plan from every (day, stock)
    O, H, L, C, A = (x.values for x in (o, h, l, c, atr))
    n, m = C.shape
    R = np.full((n, m), np.nan)
    OC = np.zeros((n, m), np.int8)                 # 1 target, -1 stop, 0 neither
    for t in range(n - HZ - 1):
        e = O[t + 1]
        risk = 2 * A[t]
        s, g = e - risk, e + 2 * risk
        hh, ll, cc = H[t + 1:t + 1 + HZ], L[t + 1:t + 1 + HZ], C[t + 1:t + 1 + HZ]
        hs = ll <= s[None]
        hg = (hh >= g[None]) & ~hs
        fs = np.where(hs.any(0), hs.argmax(0), HZ)
        fg = np.where(hg.any(0), hg.argmax(0), HZ)
        rr = np.where(fg < fs, 2.0, np.where(fs < HZ, -1.0, (cc[-1] - e) / risk))
        ok = ~np.isnan(e) & ~np.isnan(risk) & (risk > 0) & ~np.isnan(cc).any(0)
        R[t] = np.where(ok, rr, np.nan)
        OC[t] = np.where(fg < fs, 1, np.where(fs < HZ, -1, 0))
    cost = 0.002 * O[1:].copy() / (2 * A[:-1])
    COST = np.vstack([cost, np.full((1, m), np.nan)])

    F = np.stack([feat[k].values for k in FEATS], -1)        # (days, stocks, features)
    U = uni.values
    pool_days = list(range(80, n - HZ - 1, 5))
    test_days = [t for t in range(80, n - HZ - 1, 10) if idx[t] >= pd.Timestamp("2023-01-01")]
    rows = []
    rng = np.random.default_rng(19)
    for qi, t in enumerate(test_days):
        pdays = [p for p in pool_days if p + HZ + 1 <= t]
        Xp = F[pdays].reshape(-1, len(FEATS))
        yR = R[pdays].reshape(-1)
        yO = OC[pdays].reshape(-1)
        okp = U[pdays].reshape(-1) & ~np.isnan(Xp).any(1) & ~np.isnan(yR)
        Xp, yR, yO = Xp[okp], yR[okp], yO[okp]
        Xt = F[t]
        okt = U[t] & ~np.isnan(Xt).any(1) & ~np.isnan(R[t])
        js = np.where(okt)[0]
        if len(js) == 0 or len(Xp) < 5 * K:
            continue
        nn = NearestNeighbors(n_neighbors=K).fit(Xp)
        _, ind = nn.kneighbors(Xt[js])
        # 10,000 draws from the neighbours' real outcomes
        draws = ind[:, rng.integers(0, K, size=DRAWS)]
        dR, dO = yR[draws], yO[draws]
        for r_, j in enumerate(js):
            rows.append((idx[t], codes[j], (dO[r_] == 1).mean(), (dO[r_] == -1).mean(), dR[r_].mean(),
                         OC[t, j], R[t, j], R[t, j] - COST[t, j], *Xt[j]))
        if qi % 10 == 0:
            print("  %d / %d test days (%s), pool %d" % (qi, len(test_days), idx[t].date(), len(Xp)), file=sys.stderr)
    df = pd.DataFrame(rows, columns=["date", "code", "p_target", "p_stop", "sim_R", "outcome", "R", "R_net"] + FEATS)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "analog_sim_trades.csv.gz"), index=False)
    report(df)


def report(df):
    df["period"] = np.where(df.date < SPLIT, "IS 2023-01〜2024-03", "OOS 2024-04〜")
    print("trades %d; actual target %.1f%% stop %.1f%%; R %+.3f net %+.3f" % (
        len(df), 100 * (df.outcome == 1).mean(), 100 * (df.outcome == -1).mean(), df.R.mean(), df.R_net.mean()))
    df["q"] = df.groupby("date").sim_R.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    g = df.groupby(["period", "q"]).agg(n=("R", "size"), sim_R=("sim_R", "mean"), f_target=("p_target", "mean"),
                                        a_target=("outcome", lambda x: (x == 1).mean()),
                                        f_stop=("p_stop", "mean"), a_stop=("outcome", lambda x: (x == -1).mean()),
                                        R=("R", "mean"), R_net=("R_net", "mean"))
    print(g.round(3).to_string())
    # top minus bottom quintile per test day: is the spread consistent?
    d = df.groupby(["period", "date"]).apply(lambda x: x[x.q == 4].R.mean() - x[x.q == 0].R.mean())
    for p, s in d.groupby(level=0):
        print("%s: top-bottom R %+.3f per test day, t %.1f, positive %d/%d" % (
            p, s.mean(), s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), (s > 0).sum(), len(s)))
    print("rank corr sim_R vs R: IS %+.3f OOS %+.3f" % tuple(
        x.sim_R.rank().corr(x.R.rank()) for _, x in df.groupby("period")))
    print("\neach feature alone: actual R by quintile (OOS)")
    o = df[df.period.str.startswith("OOS")]
    for f in FEATS:
        qq = pd.qcut(o[f].rank(method="first"), 5, labels=False)
        print("  %-8s " % f + " ".join("%+.3f" % o.R[qq == i].mean() for i in range(5)))


if __name__ == "__main__":
    main()
