#!/usr/bin/env python3
"""Backtest of the stock-picking method in the press release for 投資家Go's book
『AIに9割まかせる ほぼほったらかし株式投資』 (KADOKAWA, 2026-09), as far as the release and its
figures state it:

  1 利益        the company's profit is growing (quarterly results, PER, PEG)
  2 トレンド    buy only after the downtrend has clearly turned into an uptrend: the fall stalls, a base
                forms, then highs and lows step up ("下降中の予測買いはNG")
  3 リスクリワード  decide the stop first
  sell          after the top, when the price breaks the previous swing low ("前回安値のライン")

The release does not give the book's exact numbers, so they are fixed here, before running:

Trend turn (daily bars, swing points confirmed 5 sessions later):
  - a downtrend before: the bottom L1 is the lowest low of the previous 120 sessions and at least 15 %
    under the highest high of the 120 sessions before it
  - then a swing high H1, then a higher swing low L2 > L1 (the base and the first higher low)
  - entry signal: the first close above H1 (a higher high) within 40 sessions of L2's confirmation, with
    the close above the 25-day average; buy at the next open
Stop and exit:
  - initial stop: L2 (the previous low). Every later confirmed swing low that is higher raises it.
  - sell at the next open after a close under the stop. At most 250 sessions.
Profit (as of the latest disclosure before the signal; a disclosure counts from the next session):
  growth  the latest results: cumulative operating profit and EPS both up on the same period a year
          earlier, and this year's EPS forecast above last year's EPS
  value   PER on the forecast EPS between 0 and 15, or PEG (PER / forecast EPS growth in %) under 1
Variants: trend only, trend + growth, trend + growth + value, and the same exit on random entries
(a placebo: does the entry rule add anything?). Plus growth + value without the chart rule, held 60
sessions, for the "profit" leg alone.
Costs: 0.2 % per round trip. Periods: in-sample 2022-06 .. 2024-03, out-of-sample 2024-04 ..
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

COST = 0.002
K = 5
SPLIT = pd.Timestamp("2024-04-01")
START = pd.Timestamp("2022-06-01")


# ---------------------------------------------------------------- fundamentals

def fundamentals(data, index, codes):
    f = pd.read_parquet(os.path.join(data, "fin_summary.parquet"))
    f["Code"] = f["Code"].astype(str)
    f = f[f["Code"].isin(set(codes))]
    for c in ("OP", "EPS", "FEPS"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f["eff"] = (pd.to_datetime(f["DiscDate"]) + pd.Timedelta(days=1)).astype("datetime64[ns]")
    st = f[f["DocType"].str.contains("FinancialStatements", na=False)].copy()
    st["fy"] = pd.to_datetime(st["CurFYSt"])
    # the same period a year earlier
    prev = st[["Code", "CurPerType", "fy", "OP", "EPS"]].copy()
    prev["fy"] = prev["fy"] + pd.DateOffset(years=1)
    prev = prev.drop_duplicates(["Code", "CurPerType", "fy"], keep="last")
    st = st.merge(prev, on=["Code", "CurPerType", "fy"], how="left", suffixes=("", "_py"))
    # last full year's EPS
    fy = st[st["CurPerType"] == "FY"][["Code", "fy", "EPS"]].rename(columns={"EPS": "EPS_lastFY"})
    fy["fy"] = fy["fy"] + pd.DateOffset(years=1)
    fy = fy.drop_duplicates(["Code", "fy"], keep="last")
    st = st.merge(fy, on=["Code", "fy"], how="left")
    st["growth"] = (st["OP"] > st["OP_py"]) & (st["EPS"] > st["EPS_py"]) & (st["OP_py"] > 0)
    st = st.sort_values("eff")
    # forecasts: any document with a FEPS (results or revisions), latest wins
    fc = f[f["FEPS"].notna()][["Code", "eff", "FEPS"]].sort_values("eff")
    out = {}
    days = pd.DataFrame({"eff": pd.DatetimeIndex(index).astype("datetime64[ns]")})
    sa = {k: g[["eff", "growth", "EPS_lastFY"]] for k, g in st.groupby("Code")}
    sb = {k: g[["eff", "FEPS"]] for k, g in fc.groupby("Code")}
    for code in codes:
        a = sa.get(code)
        b = sb.get(code, pd.DataFrame({"eff": pd.Series(dtype="datetime64[ns]"), "FEPS": pd.Series(dtype=float)}))
        if a is None:
            continue
        m = pd.merge_asof(days, a, on="eff")
        m = pd.merge_asof(m, b, on="eff")
        out[code] = m.set_index("eff")
    return out


# ---------------------------------------------------------------- trend turn + exit, per stock

def signals_and_trades(o, h, l, c, ma25, rng=None):
    """Entry signals (index of the signal day) and, for each, (entry idx, exit idx, stop at entry)."""
    n = len(c)
    lows = lab._pivots(l, K, "low")
    highs = lab._pivots(h, K, "high")
    low_set = np.zeros(n, bool)
    low_set[lows] = True
    sigs = []
    hi_arr = np.array(highs)
    for j in range(1, len(lows)):
        L2 = lows[j]
        conf = L2 + K
        if conf >= n:
            break
        # L1: the previous swing low under L2, the bottom of a downtrend
        L1 = lows[j - 1]
        if not l[L2] > l[L1] or L1 < 120:
            continue
        if l[L1] > np.nanmin(l[L1 - 120:L1 + 1]) + 1e-9:
            continue
        top = np.nanmax(h[L1 - 120:L1])
        if not l[L1] <= top * 0.85:
            continue
        hs = hi_arr[(hi_arr > L1) & (hi_arr < L2)]
        if not len(hs):
            continue
        H1 = h[hs].max()
        for t in range(conf, min(n - 1, conf + 40)):
            if np.isnan(c[t]):
                break
            if l[t] < l[L2]:
                break                     # the higher low failed
            if c[t] > H1 and c[t] > ma25[t]:
                sigs.append((t, l[L2]))
                break
    return sigs, low_set


def run_exit(t, stop0, o, l, c, low_set):
    """Enter at the next open; raise the stop to each later confirmed higher swing low; exit at the open after
    a close under the stop. -> (entry idx, exit idx, entry price, exit price, stop0) or None."""
    n = len(c)
    e = t + 1
    if e >= n or np.isnan(o[e]) or o[e] <= stop0:
        return None
    stop = stop0
    for u in range(e, min(n - 1, e + 250)):
        p = u - K                         # a swing low at p is confirmed at u
        if p > t and low_set[p] and l[p] > stop:
            stop = l[p]
        if np.isnan(c[u]):
            return None                   # delisted / missing: drop
        if c[u] < stop:
            if np.isnan(o[u + 1]):
                return None
            return e, u + 1, o[e], o[u + 1], stop0
    u = min(n - 1, e + 250)
    return (e, u, o[e], c[u], stop0) if not np.isnan(c[u]) else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    a = ap.parse_args(argv)
    w, names = lab.load(a.data)
    uni = lab.universe(w)
    idx = w["Close"].index
    codes = list(w["Close"].columns)
    O, H, L, C = (w[k].values for k in ("Open", "High", "Low", "Close"))
    MA = lab.sma(w["Close"], 25).values
    mret = (w["Close"] / w["Close"].shift(1) - 1).where(uni).mean(axis=1).fillna(0)
    mkt = (1 + mret).cumprod().values      # equal-weighted market, close to close
    print("fundamentals ...", file=sys.stderr)
    F = fundamentals(a.data, idx, codes)
    rs = np.random.RandomState(7)
    trades = []
    for j, code in enumerate(codes):
        o, h, l, c, ma = O[:, j], H[:, j], L[:, j], C[:, j], MA[:, j]
        sigs, low_set = signals_and_trades(o, h, l, c, ma)
        fj = F.get(code)

        def tag(t):
            if fj is None:
                return False, False
            r = fj.iloc[t]
            g = bool(r["growth"]) if r["growth"] == r["growth"] else False
            fe, ly = r["FEPS"], r["EPS_lastFY"]
            g = g and fe == fe and ly == ly and fe > ly
            per = c[t] / fe if fe == fe and fe > 0 else np.nan
            gr = (fe / ly - 1) * 100 if fe == fe and ly == ly and ly > 0 else np.nan
            peg = per / gr if per == per and gr == gr and gr > 0 else np.nan
            v = (per == per and 0 < per <= 15) or (peg == peg and peg < 1)
            return g, bool(v)

        for t, stop0 in sigs:
            if idx[t] < START or not uni.values[t, j]:
                continue
            r = run_exit(t, stop0, o, l, c, low_set)
            if r is None:
                continue
            g, v = tag(t)
            trades.append(("trend", code, t, *r, g, v))
        # placebo: as many random entries as this stock has days in the universe / 250, stop at the last swing low
        ok = np.where(uni.values[:, j] & (idx >= START))[0]
        lows_idx = np.where(low_set)[0]
        for t in rs.choice(ok, size=min(len(ok), max(1, len(ok) // 250)), replace=False) if len(ok) else []:
            prior = lows_idx[lows_idx + K <= t]
            if not len(prior):
                continue
            r = run_exit(t, l[prior[-1]], o, l, c, low_set)
            if r is None:
                continue
            g, v = tag(t)
            trades.append(("random", code, t, *r, g, v))
        # the profit leg alone: growth + value on the first session of each month, hold 60 sessions
        if fj is not None:
            for t in ok:
                if t + 61 >= len(idx) or idx[t].month == idx[t - 1].month:
                    continue
                g, v = tag(t)
                if g and v and not np.isnan(o[t + 1]) and not np.isnan(c[t + 60]):
                    trades.append(("profit_only_60d", code, t, t + 1, t + 60, o[t + 1], c[t + 60], np.nan, g, v))
        if j % 500 == 0:
            print("  %d / %d stocks, %d trades" % (j, len(codes), len(trades)), file=sys.stderr)

    df = pd.DataFrame(trades, columns=["kind", "code", "signal", "entry_i", "exit_i", "entry", "exit", "stop0",
                                       "growth", "value"])
    df["date"] = idx[df["signal"]]
    df["exit_date"] = idx[df["exit_i"]]
    df["ret"] = df["exit"] / df["entry"] - 1 - COST
    df["mkt"] = mkt[df["exit_i"] - 1] / mkt[df["entry_i"] - 1] - 1
    df["excess"] = df["ret"] + COST - df["mkt"]
    df["R"] = (df["exit"] - df["entry"]) / (df["entry"] - df["stop0"])
    df["days"] = df["exit_i"] - df["entry_i"]
    df["name"] = df["code"].map(names)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "book_trades.csv"), index=False)

    variants = [
        ("① トレンド転換のみ", (df.kind == "trend")),
        ("② トレンド転換 + 増益", (df.kind == "trend") & df.growth),
        ("③ トレンド転換 + 増益 + 割安", (df.kind == "trend") & df.growth & df.value),
        ("④ ランダムな買い（同じ損切り・売り）", (df.kind == "random")),
        ("⑤ ランダム + 増益 + 割安", (df.kind == "random") & df.growth & df.value),
        ("⑥ 増益 + 割安だけ（チャート無視、60日保有）", (df.kind == "profit_only_60d")),
    ]
    rows = []
    for name, m in variants:
        for per, pm in (("IS 2022-06〜2024-03", df.date < SPLIT), ("OOS 2024-04〜", df.date >= SPLIT)):
            x = df[m & pm]
            if not len(x):
                continue
            # t of the mean excess, clustered by entry month
            mon = x.groupby(x.date.dt.to_period("M"))["excess"].mean()
            t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon))) if len(mon) > 2 else np.nan
            rows.append(dict(variant=name, period=per, trades=len(x), win=(x.ret > 0).mean(), ret=x.ret.mean(),
                             median=x.ret.median(), excess=x.excess.mean(), t_month=t, R=x.R.mean(),
                             days=x.days.mean(),
                             pf=x.ret[x.ret > 0].sum() / -x.ret[x.ret < 0].sum() if (x.ret < 0).any() else np.nan))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "book_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    fmt = res.copy()
    for k in ("win", "ret", "median", "excess"):
        fmt[k] = (100 * fmt[k]).round(2)
    print(fmt.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
