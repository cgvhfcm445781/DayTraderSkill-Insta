#!/usr/bin/env python3
"""Swing-trade pattern discovery on 5 years of J-Quants daily bars (2021-12 ..).

    python3 research/fetch_jquants.py --out /home/user/jq_data      # once
    python3 research/swing.py --data /home/user/jq_data             # -> research/out/swing_*.csv

Same idea as research/discover.py (the data proposes the conditions, later data judges them), set up
for swing trades:

Holding:  buy the next open, sell at the close 5, 10 or 20 sessions later.
Measured: excess over the equal-weighted market (did the pick beat just holding everything?) and the
          raw return net of a 0.2 % round trip (did it make money?).
Features (known at the close; quintiles across the day's stocks unless noted):
  r1 r5 r20 r60 r120   returns over 1 .. 120 days
  gap body clv         today's candle: open gap, body, close in the range
  vol vol5             today's volume / 20-day average; 5-day average volume / 60-day average
  dev25 dev75          close vs the 25- and 75-day averages
  slope25              the 25-day average vs 5 days ago
  pos20 hi120          place in the 20-day range; close vs the 120-day high
  vola rsi liq         20-day volatility, RSI(14), 20-day trading value (size)
  mkt20                the market's own 20-day return, fixed bins: under -5 %, -5..-1.5, -1.5..+1.5,
                       +1.5..+5, over +5 % (the regime the trade starts in)
Conditions: every single bin and every pair of bins of two features.
Periods:  D 2022-06 .. 2024-03 (features need 120 days)   V 2024-04 .. 2025-03   T 2025-04 ..
          with a 20-session gap after D and after V so no trade crosses over.
t-stat:   Newey-West, lag = the holding period, on the daily mean of the signals: holdings that
          overlap are not counted as independent.
Selection (D and V only): D 500+ signals on 100+ days and |t| >= 4; V same sign and |t| >= 2.
Confirmed in T: same sign, |t| >= 2. A long is "tradable" if both the T excess and the T raw net of
cost are above 0.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import discover as dsc  # noqa: E402
import pattern_lab as lab  # noqa: E402

D_END = pd.Timestamp("2024-03-31")
V_END = pd.Timestamp("2025-03-31")
GAP = 20
COST = 0.002
HZ = (5, 10, 20)
FEATURE_JA = dict(dsc.FEATURE_JA, r60="60日騰落率", r120="120日騰落率", vol5="出来高トレンド（5日/60日）",
                  dev75="75日線乖離率", slope25="25日線の傾き", hi120="120日高値からの距離",
                  mkt20="市場全体の20日騰落")
MKT20 = {1: "-5%未満", 2: "-5%〜-1.5%", 3: "-1.5%〜+1.5%", 4: "+1.5%〜+5%", 5: "+5%超"}


def features(w, uni):
    o, h, l, c, v, val = (w[k] for k in ("Open", "High", "Low", "Close", "Volume", "Value"))
    ret = c / c.shift(1) - 1
    rng = (h - l).replace(0, np.nan)
    ma25 = lab.sma(c, 25)
    F = {
        "r1": ret, "r5": c / c.shift(5) - 1, "r20": c / c.shift(20) - 1, "r60": c / c.shift(60) - 1,
        "r120": c / c.shift(120) - 1, "gap": o / c.shift(1) - 1, "body": c / o - 1, "clv": (c - l) / rng,
        "vol": v / lab.sma(v, 20).shift(1), "vol5": lab.sma(v, 5) / lab.sma(v, 60),
        "dev25": c / ma25 - 1, "dev75": c / lab.sma(c, 75) - 1, "slope25": ma25 / ma25.shift(5) - 1,
        "pos20": (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min()).replace(0, np.nan),
        "hi120": c / h.rolling(120).max() - 1, "vola": ret.rolling(20).std(), "rsi": lab.rsi(c),
        "liq": lab.sma(val, 20),
    }
    bins = {}
    for k, x in F.items():
        pct = x.where(uni).rank(axis=1, pct=True)
        b = np.ceil(pct.values * 5)
        bins[k] = np.where(np.isnan(b), 0, np.clip(b, 1, 5)).astype(np.int8)
    # the market's 20-day return: the equal-weighted index of the universe
    mret = ret.where(uni).mean(axis=1).fillna(0)
    m20 = ((1 + mret).rolling(20).apply(np.prod, raw=True) - 1).values
    mb = np.select([m20 < -0.05, m20 < -0.015, m20 <= 0.015, m20 <= 0.05, m20 > 0.05], [1, 2, 3, 4, 5], 0)
    bins["mkt20"] = np.repeat(mb[:, None], c.shape[1], axis=1).astype(np.int8)
    for k in bins:
        bins[k] = np.where(uni.values, bins[k], 0).astype(np.int8)
    return bins, mret


def targets(w, uni):
    o, c = w["Open"], w["Close"]
    entry = o.shift(-1)
    out = {}
    for hz in HZ:
        r = (c.shift(-hz) / entry - 1).where(uni)
        out[hz] = (r.sub(r.mean(axis=1), axis=0).values, r.values)
    return out


def periods(index):
    idx = np.arange(len(index))
    start = 125                                    # r120 / hi120 need 120 sessions
    d_last = np.searchsorted(index, D_END, side="right") - 1
    v_last = np.searchsorted(index, V_END, side="right") - 1
    return {"D": idx[start:d_last + 1 - GAP], "V": idx[d_last + 1:v_last + 1 - GAP],
            "T": idx[v_last + 1:len(index) - max(HZ)]}


def nw_t(x, lag):
    """Newey-West t of the mean of x (a series in time order)."""
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def stat(mask, X, rows, lag):
    m = mask[rows]
    x = X[rows]
    ok = m & ~np.isnan(x)
    cnt = ok.sum(axis=1)
    s = np.where(ok, x, 0.0).sum(axis=1)
    days = cnt > 0
    n, nd = int(cnt.sum()), int(days.sum())
    if nd < 10:
        return n, nd, np.nan, np.nan
    dm = s[days] / cnt[days]
    return n, nd, float(dm.mean()), nw_t(dm, lag)


def conditions(bins):
    keys = list(bins)
    singles = [((k, b),) for k in keys for b in range(1, 6)]
    pairs = [((k1, b1), (k2, b2)) for k1, k2 in itertools.combinations(keys, 2)
             for b1 in range(1, 6) for b2 in range(1, 6)]
    return singles + pairs


def ja_of(cond):
    words = []
    for k, b in cond:
        if k == "mkt20":
            words.append("市場全体の20日騰落 " + MKT20[b])
        else:
            words.append("%s 第%d五分位%s" % (FEATURE_JA[k], b, {1: "（最低）", 5: "（最高）"}.get(b, "")))
    return " × ".join(words)


def discover(bins, T, P):
    rows = []
    conds = conditions(bins)
    for i, cond in enumerate(conds):
        if i % 1000 == 0:
            print("  %d / %d" % (i, len(conds)), file=sys.stderr)
        mask = dsc.mask_of(cond, bins)
        for hz, (X, R) in T.items():
            nD, dD, mD, tD = stat(mask, X, P["D"], hz)
            if nD < 500 or dD < 100 or np.isnan(tD) or abs(tD) < 4.0:
                continue
            nV, dV, mV, tV = stat(mask, X, P["V"], hz)
            _, _, rD, _ = stat(mask, R, P["D"], hz)
            _, _, rV, _ = stat(mask, R, P["V"], hz)
            rows.append(dict(cond=dsc.name_of(cond), ja=ja_of(cond), h=hz, n_D=nD, ex_D=mD, t_D=tD, raw_D=rD,
                             n_V=nV, ex_V=mV, t_V=tV, raw_V=rV, _cond=cond))
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    sel = df[(np.sign(df.t_V) == np.sign(df.t_D)) & (df.t_V.abs() >= 2.0)].copy()
    sel["score"] = sel.t_D.abs() + sel.t_V.abs()
    return df, sel.sort_values("score", ascending=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    a = ap.parse_args(argv)
    w, names = lab.load(a.data)
    uni = lab.universe(w)
    bins, mret = features(w, uni)
    T = targets(w, uni)
    idx = w["Close"].index
    P = periods(idx)
    for k in "DVT":
        print("%s %s..%s (%d days)" % (k, idx[P[k][0]].date(), idx[P[k][-1]].date(), len(P[k])), file=sys.stderr)
    master = pd.read_parquet(os.path.join(a.data, "master.parquet")).sort_values("Date").drop_duplicates(
        "Code", keep="last")
    mi = master.set_index(master["Code"].astype(str))
    codes = w["Close"].columns
    big = np.array([mi.loc[c, "ScaleCat"] in ("TOPIX Core30", "TOPIX Large70", "TOPIX Mid400") if c in mi.index
                    else False for c in codes])
    sector = np.array([mi.loc[c, "S17Nm"] if c in mi.index else "?" for c in codes])

    # what the market itself did, for context
    base = {}
    for hz, (X, R) in T.items():
        allm = uni.values
        base[hz] = {p: stat(allm, R, P[p], hz)[2] for p in "DVT"}
    print("market (all stocks, raw) per holding:", json.dumps(base), file=sys.stderr)

    allc, sel = discover(bins, T, P)
    print("tested %d conditions x %d holdings; %d pass D; %d pass D and V" % (
        len(conditions(bins)), len(HZ), len(allc), len(sel)), file=sys.stderr)
    kept = dsc.dedupe(sel, bins, P, limit=60) if len(sel) else sel
    rows = []
    for _, r in kept.iterrows():
        mask = dsc.mask_of(r["_cond"], bins)
        X, R = T[r["h"]]
        nT, dT, mT, tT = stat(mask, X, P["T"], r["h"])
        _, _, rawT, traw = stat(mask, R, P["T"], r["h"])
        u = dsc.universality(r, bins, {r["h"]: T[r["h"]]}, P, big, sector)
        conf = bool(np.sign(tT) == np.sign(r["t_D"]) and abs(tT) >= 2.0)
        rec = {k: v for k, v in r.items() if not k.startswith("_") and k != "score"}
        rec.update(n_T=nT, ex_T=mT, t_T=tT, raw_T=rawT, confirmed=conf,
                   tradable_long=bool(conf and r["t_D"] > 0 and mT > 0 and rawT - COST > 0),
                   **{k: (v[1] if isinstance(v, tuple) else v) for k, v in u.items()})
        rows.append(rec)
        print("%s h%-2d D %+.2f%%(t%+.1f) V %+.2f%%(t%+.1f) T %+.2f%%(t%+.1f) raw %+.2f%%  %s" % (
            "OK " if conf else "-- ", r["h"], 100 * r["ex_D"], r["t_D"], 100 * r["ex_V"], r["t_V"], 100 * mT, tT,
            100 * rawT, r["cond"]), file=sys.stderr)
    out = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "swing_patterns.csv"), index=False)
    if len(allc):
        allc.drop(columns=["_cond"]).to_csv(os.path.join(a.out, "swing_all_D.csv"), index=False)
    ss = dsc.stock_specific(bins, {hz: T[hz] for hz in (5, 20)}, P, codes)
    with open(os.path.join(a.out, "swing_stock_specific.json"), "w") as fh:
        json.dump({"market_raw": base, "stock_specific": ss}, fh, indent=1)
    print(json.dumps(ss, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
