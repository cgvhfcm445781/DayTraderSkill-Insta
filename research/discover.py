#!/usr/bin/env python3
"""Pattern discovery: let the data find winning and losing conditions, then test them on later data.

    python3 research/discover.py --data /path/to/data_jq        # -> research/out/discover_*.csv

The rules, fixed before running:

Features (known at the close of day t), each cut into quintiles across the stocks of the day
(1 = lowest 20 %, 5 = highest), plus three calendar / market features:
  r1 r5 r20     return over 1 / 5 / 20 days
  gap           today's open vs yesterday's close
  body          close vs open, as a share of the open
  clv           where the close sits in the day's range (0 low .. 1 high)
  vol           volume vs its 20-day average
  dev25         close vs its 25-day average
  pos20         where the close sits in the 20-day high-low range
  vola          20-day volatility of daily returns
  rsi           14-day RSI
  liq           20-day average trading value (a size proxy)
  hi60          close vs the 60-day high
  rel1          today's return minus the market's
  mkt           the market today (equal-weighted return): 1 under -1 %, 2 -1..-0.3, 3 flat, 4 0.3..1, 5 over 1 %
  dow           weekday of day t (1 Mon .. 5 Fri)
Conditions: every single bin (about 80) and every pair of bins of two different features (about 3,000).

Targets (excess over the equal-weighted market entered and exited at the same prices):
  h0  buy the next open, sell the next close (a day trade)
  h5  buy the next open, sell 5 sessions later at the close

Periods (with a 5-day gap between them so no trade crosses into the next):
  D discovery    up to 2025-09-30
  V validation   2025-10-01 .. 2026-03-31
  T test         2026-04-01 ..
Selection (on D and V only; T is looked at once, at the end):
  D: at least 300 signals on 50+ days and |t| >= 4.0 (about 6,000 tests: a Bonferroni-like bar)
  V: the same sign and |t| >= 2.0
  then drop near-duplicates (a pattern whose signals overlap 50 %+ with a stronger one)
Confirmed in T: the same sign and |t| >= 2.0. Tradable as a long: T excess net of the 0.2 % round
trip above 0. t = the mean of daily mean excess / its standard error over signal days.

Universality, for each confirmed pattern:
  size     TOPIX 500 vs the rest; sector (17 sectors): how many point the same way
  stocks   per stock (5+ signals in D+V and in T): share of stocks with the same sign, and whether
           the stocks where it worked best in D+V are still the best in T
Stock-specific patterns: for every stock and every single condition, the stock's own excess in
D+V vs in T, after taking out the condition's market-wide average. If stocks had patterns of their
own, the two would correlate. Also: pick each stock's best (and worst) single condition on D+V and
see what it does in T.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

D_END = pd.Timestamp("2025-09-30")
V_END = pd.Timestamp("2026-03-31")
GAP = 5
COST = 0.002
FEATURE_JA = {
    "r1": "当日の騰落率", "r5": "5日騰落率", "r20": "20日騰落率", "gap": "寄り付きの窓（前日終値比）",
    "body": "ローソク足の実体（終値/始値）", "clv": "終値の位置（当日の高値安値の中）", "vol": "出来高（20日平均比）",
    "dev25": "25日線乖離率", "pos20": "20日レンジ内の位置", "vola": "20日ボラティリティ", "rsi": "RSI(14)",
    "liq": "売買代金（規模）", "hi60": "60日高値からの距離", "rel1": "当日の対市場騰落率",
    "mkt": "市場全体の当日騰落", "dow": "曜日",
}


# ---------------------------------------------------------------- features

def features(w, uni):
    o, h, l, c, v, val = (w[k] for k in ("Open", "High", "Low", "Close", "Volume", "Value"))
    ret = c / c.shift(1) - 1
    mret = ret.where(uni).mean(axis=1)
    rng = (h - l).replace(0, np.nan)
    F = {
        "r1": ret, "r5": c / c.shift(5) - 1, "r20": c / c.shift(20) - 1,
        "gap": o / c.shift(1) - 1, "body": c / o - 1, "clv": (c - l) / rng,
        "vol": v / lab.sma(v, 20).shift(1), "dev25": c / lab.sma(c, 25) - 1,
        "pos20": (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min()).replace(0, np.nan),
        "vola": ret.rolling(20).std(), "rsi": lab.rsi(c), "liq": lab.sma(val, 20),
        "hi60": c / h.rolling(60).max() - 1, "rel1": ret.sub(mret, axis=0),
    }
    bins = {}
    for k, x in F.items():
        pct = x.where(uni).rank(axis=1, pct=True)
        b = np.ceil(pct.values * 5)
        bins[k] = np.where(np.isnan(b), 0, np.clip(b, 1, 5)).astype(np.int8)
    m = mret.values
    mb = np.select([m < -0.01, m < -0.003, m <= 0.003, m <= 0.01, m > 0.01], [1, 2, 3, 4, 5], 0)
    bins["mkt"] = np.repeat(mb[:, None], c.shape[1], axis=1).astype(np.int8)
    dow = np.array([d.weekday() + 1 for d in c.index])
    bins["dow"] = np.repeat(dow[:, None], c.shape[1], axis=1).astype(np.int8)
    for k in bins:
        bins[k] = np.where(uni.values, bins[k], 0).astype(np.int8)
    return bins


def targets(w, uni):
    fwd = lab.forward_returns(w)
    out = {}
    for hz in (0, 5):
        r = fwd[hz].where(uni)
        out[hz] = (r.sub(r.mean(axis=1), axis=0).values, r.values)
    return out


def periods(index):
    idx = np.arange(len(index))
    d_last = np.searchsorted(index, D_END, side="right") - 1
    v_last = np.searchsorted(index, V_END, side="right") - 1
    return {"D": idx[:d_last + 1 - GAP], "V": idx[d_last + 1:v_last + 1 - GAP], "T": idx[v_last + 1:]}


# ---------------------------------------------------------------- statistics

def spearman(a, b):
    """Rank correlation without scipy."""
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(a.corr(b))


def stat(mask, X, rows):
    m = mask[rows]
    x = X[rows]
    ok = m & ~np.isnan(x)
    cnt = ok.sum(axis=1)
    s = np.where(ok, x, 0.0).sum(axis=1)
    days = cnt > 0
    n, nd = int(cnt.sum()), int(days.sum())
    if nd < 3:
        return n, nd, np.nan, np.nan
    dm = s[days] / cnt[days]
    sd = dm.std(ddof=1)
    return n, nd, float(dm.mean()), float(dm.mean() / (sd / np.sqrt(nd))) if sd > 0 else np.nan


def conditions(bins):
    keys = list(bins)
    singles = [((k, b),) for k in keys for b in range(1, 6)]
    pairs = [((k1, b1), (k2, b2)) for k1, k2 in itertools.combinations(keys, 2)
             for b1 in range(1, 6) for b2 in range(1, 6)]
    return singles + pairs


def mask_of(cond, bins):
    m = None
    for k, b in cond:
        x = bins[k] == b
        m = x if m is None else (m & x)
    return m


def name_of(cond):
    return " & ".join("%s=%d" % kb for kb in cond)


def ja_of(cond):
    words = []
    for k, b in cond:
        if k == "mkt":
            words.append("市場全体 " + {1: "-1%未満", 2: "-1%〜-0.3%", 3: "ほぼ横ばい", 4: "+0.3%〜+1%", 5: "+1%超"}[b])
        elif k == "dow":
            words.append("曜日 " + "月火水木金"[b - 1])
        else:
            words.append("%s 第%d五分位%s" % (FEATURE_JA[k], b, {1: "（最低）", 5: "（最高）"}.get(b, "")))
    return " × ".join(words)


# ---------------------------------------------------------------- discovery

def discover(bins, T, P):
    rows = []
    for cond in conditions(bins):
        mask = mask_of(cond, bins)
        for hz, (X, _) in T.items():
            nD, dD, mD, tD = stat(mask, X, P["D"])
            if nD < 300 or dD < 50 or np.isnan(tD) or abs(tD) < 4.0:
                continue
            nV, dV, mV, tV = stat(mask, X, P["V"])
            rows.append(dict(cond=name_of(cond), ja=ja_of(cond), h=hz, n_D=nD, ex_D=mD, t_D=tD,
                             n_V=nV, ex_V=mV, t_V=tV, _cond=cond))
    df = pd.DataFrame(rows)
    sel = df[(np.sign(df.t_V) == np.sign(df.t_D)) & (df.t_V.abs() >= 2.0)].copy()
    sel["score"] = sel.t_D.abs() + sel.t_V.abs()
    return df, sel.sort_values("score", ascending=False)


def dedupe(sel, bins, P, limit=25):
    """Keep the strongest; drop a pattern whose D+V signals overlap 50 %+ with a kept one (same h, sign)."""
    rows = np.concatenate([P["D"], P["V"]])
    kept, masks = [], []
    for _, r in sel.iterrows():
        m = mask_of(r["_cond"], bins)[rows]
        dup = False
        for (kr, km) in zip(kept, masks):
            if kr["h"] != r["h"] or np.sign(kr["t_D"]) != np.sign(r["t_D"]):
                continue
            inter = (m & km).sum()
            if inter / max(1, min(m.sum(), km.sum())) >= 0.5:
                dup = True
                break
        if not dup:
            kept.append(r)
            masks.append(m)
        if len(kept) >= limit:
            break
    return pd.DataFrame(kept)


# ---------------------------------------------------------------- universality

def per_group(mask, X, rows, groups):
    """{group: (n, mean excess)} pooled over signals."""
    out = {}
    m = mask[rows] & ~np.isnan(X[rows])
    x = np.where(m, X[rows], 0.0)
    s, c = x.sum(axis=0), m.sum(axis=0)
    for g in np.unique(groups):
        sel = groups == g
        n = int(c[sel].sum())
        if n >= 30:
            out[g] = (n, float(s[sel].sum() / n))
    return out


def per_stock(mask, X, rows):
    m = mask[rows] & ~np.isnan(X[rows])
    return np.where(m, X[rows], 0.0).sum(axis=0), m.sum(axis=0)


def universality(r, bins, T, P, big, sector):
    mask = mask_of(r["_cond"], bins)
    X, _ = T[r["h"]]
    sign = np.sign(r["t_D"])
    dv = np.concatenate([P["D"], P["V"]])
    res = {}
    for part, rows in (("DV", dv), ("T", P["T"])):
        g = per_group(mask, X, rows, big)
        res["%s_big" % part] = g.get(True, (0, np.nan))
        res["%s_small" % part] = g.get(False, (0, np.nan))
    sec = per_group(mask, X, P["T"], sector)
    res["T_sectors_same"] = sum(1 for n, m in sec.values() if np.sign(m) == sign)
    res["T_sectors"] = len(sec)
    s1, c1 = per_stock(mask, X, dv)
    s2, c2 = per_stock(mask, X, P["T"])
    ok = (c1 >= 5) & (c2 >= 5)
    a, b = s1[ok] / c1[ok], s2[ok] / c2[ok]
    res["stocks"] = int(ok.sum())
    res["stocks_same_sign_T"] = float((np.sign(b) == sign).mean()) if ok.any() else np.nan
    if ok.sum() >= 20:
        res["stock_corr_DV_T"] = spearman(a, b)
        q = pd.Series(a).rank(pct=True).values
        res["T_ex_best_quartile"] = float(b[q >= 0.75].mean())
        res["T_ex_worst_quartile"] = float(b[q <= 0.25].mean())
    return res


def stock_specific(bins, T, P, codes, min_n=8):
    """Do stocks have patterns of their own? Single conditions only."""
    dv = np.concatenate([P["D"], P["V"]])
    singles = [c for c in conditions(bins) if len(c) == 1]
    out = {}
    for hz, (X, _) in T.items():
        A, B, CA, CB = [], [], [], []
        for cond in singles:
            mask = mask_of(cond, bins)
            s1, c1 = per_stock(mask, X, dv)
            s2, c2 = per_stock(mask, X, P["T"])
            A.append(s1), CA.append(c1), B.append(s2), CB.append(c2)
        A, B, CA, CB = map(np.array, (A, B, CA, CB))            # (conditions, stocks)
        with np.errstate(invalid="ignore", divide="ignore"):
            mA, mB = A / CA, B / CB
        ok = (CA >= min_n) & (CB >= min_n)
        # the stock-specific part: a stock's excess under a condition minus the condition's average
        poolA = np.nansum(A, axis=1) / CA.sum(axis=1)
        poolB = np.nansum(B, axis=1) / CB.sum(axis=1)
        dA, dB = (mA - poolA[:, None])[ok], (mB - poolB[:, None])[ok]
        corr = spearman(dA, dB)
        # each stock's own best / worst condition on D+V, then T
        best_T, worst_T, base_T, best_sp, worst_sp = [], [], [], [], []
        for j in range(A.shape[1]):
            okj = ok[:, j]
            if okj.sum() < 10:
                continue
            ia = np.where(okj)[0]
            best = ia[np.argmax(mA[ia, j])]
            worst = ia[np.argmin(mA[ia, j])]
            best_T.append(mB[best, j])
            worst_T.append(mB[worst, j])
            base_T.append(np.nanmean(mB[ia, j]))
            best_sp.append(mB[best, j] - poolB[best])
            worst_sp.append(mB[worst, j] - poolB[worst])
        best_T, worst_T, base_T, best_sp, worst_sp = map(np.array, (best_T, worst_T, base_T, best_sp, worst_sp))

        def tt(x):
            return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
        out[hz] = {"pairs": int(ok.sum()), "corr_stock_part_DV_T": corr, "stocks": len(best_T),
                   "own_best_T": float(best_T.mean()), "own_best_T_t": tt(best_T - base_T),
                   "own_worst_T": float(worst_T.mean()), "own_worst_T_t": tt(worst_T - base_T),
                   "baseline_T": float(base_T.mean()),
                   # the same, minus what the condition did across all stocks in T: the stock's own part
                   "own_best_stock_part_T": float(best_sp.mean()), "own_best_stock_part_t": tt(best_sp),
                   "own_worst_stock_part_T": float(worst_sp.mean()), "own_worst_stock_part_t": tt(worst_sp)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/cgvhfcm445781/claude/data_jq")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    a = ap.parse_args(argv)
    w, names = lab.load(a.data)
    uni = lab.universe(w)
    bins = features(w, uni)
    T = targets(w, uni)
    P = periods(w["Close"].index)
    idx = w["Close"].index
    print("D %s..%s (%d days)  V %s..%s (%d)  T %s..%s (%d)" % (
        idx[P["D"][0]].date(), idx[P["D"][-1]].date(), len(P["D"]), idx[P["V"][0]].date(), idx[P["V"][-1]].date(),
        len(P["V"]), idx[P["T"][0]].date(), idx[P["T"][-1]].date(), len(P["T"])), file=sys.stderr)
    master = pd.read_parquet(os.path.join(a.data, "master.parquet")).sort_values("Date").drop_duplicates("Code", keep="last")
    mi = master.set_index(master["Code"].astype(str))
    codes = w["Close"].columns
    big = np.array([mi.loc[c, "ScaleCat"] in ("TOPIX Core30", "TOPIX Large70", "TOPIX Mid400") if c in mi.index
                    else False for c in codes])
    sector = np.array([mi.loc[c, "S17Nm"] if c in mi.index else "?" for c in codes])

    allc, sel = discover(bins, T, P)
    print("tested %d conditions x 2 horizons; %d pass D; %d pass D and V" % (
        len(conditions(bins)), len(allc), len(sel)), file=sys.stderr)
    kept = dedupe(sel, bins, P, limit=40)
    rows = []
    for _, r in kept.iterrows():
        mask = mask_of(r["_cond"], bins)
        X, R = T[r["h"]]
        nT, dT, mT, tT = stat(mask, X, P["T"])
        _, _, rawT, _ = stat(mask, R, P["T"])
        u = universality(r, bins, T, P, big, sector)
        conf = (np.sign(tT) == np.sign(r["t_D"])) and abs(tT) >= 2.0
        rec = {k: v for k, v in r.items() if not k.startswith("_") and k != "score"}
        rec.update(n_T=nT, ex_T=mT, t_T=tT, raw_T=rawT, confirmed=bool(conf),
                   long_net_T=(mT - COST) if r["t_D"] > 0 else np.nan, **{k: (v if not isinstance(v, tuple) else
                                                                               v[1]) for k, v in u.items()})
        rows.append(rec)
        print("%s h%d D %+.2f%%(t%+.1f) V %+.2f%%(t%+.1f) T %+.2f%%(t%+.1f) %s  [%s]" % (
            "OK " if conf else "-- ", r["h"], 100 * r["ex_D"], r["t_D"], 100 * r["ex_V"], r["t_V"], 100 * mT, tT,
            r["cond"], r["ja"]), file=sys.stderr)
    out = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "discover_patterns.csv"), index=False)
    allc.drop(columns=["_cond"]).to_csv(os.path.join(a.out, "discover_all_D.csv"), index=False)
    ss = stock_specific(bins, T, P, codes)
    with open(os.path.join(a.out, "discover_stock_specific.json"), "w") as fh:
        json.dump(ss, fh, indent=1)
    print(json.dumps(ss, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
