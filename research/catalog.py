#!/usr/bin/env python3
"""Strategies that research papers, brokers and trading tools say work, tested one by one on 5 years
of J-Quants data (2021-12 .. 2026-12), the same way for all:

    python3 research/catalog.py --data /home/user/jq_data

A signal on day t (known at its close) buys at the next open and sells at the close h sessions later.
Measured: the excess over the equal-weighted universe over the same window, net of a 0.2 % round trip;
t clustered by the month of the signal; in-sample to 2024-03 and out-of-sample after, so each period
can be judged on its own.

Earnings (J-Quants statements; a disclosure on day D is first traded on the next session, and the
signal day is that session, so the first reaction day is NOT captured: what is left is the drift):
  rev_up / rev_down     forecast revision (EarnForecastRevision) of this year's operating profit, up or
                        down 5 %+ vs the previous forecast for the same year  [PEAD, Monex 2025 study]
  q1_rev_up             a 1Q results release that raises the full-year operating profit forecast
  surprise_up           results whose cumulative operating profit is 20 %+ above the same period a year
                        earlier AND the reaction day closed 3 %+ above the day before ("決算ギャップアップ")
  surprise_down         the mirror: 20 %+ below and the reaction day down 3 %+
  pre_earnings          buy 5 sessions before a results release, sell the session before it
Prices / fundamentals, monthly (first session of each month, top fifth of the universe, hold 20):
  mom_12_1              return from 12 months to 1 month ago   [Jegadeesh-Titman]
  high_52w              close / 52-week high                   [George-Hwang]
  low_pbr, low_per, high_yield, high_roe, low_vol, value_quality (low PBR and high ROE, both top 40 %)
Calendar:
  div_runup             dividend yield 3.5 %+, buy 20 sessions before the last day with rights for a
                        March or September record date, sell at that day's close   [配当取り]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

COST = 0.002
SPLIT = pd.Timestamp("2024-04-01")


def num(df, cols):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    a = ap.parse_args(argv)
    w, names = lab.load(a.data)
    uni = lab.universe(w)
    idx = w["Close"].index
    codes = list(w["Close"].columns)
    col = {c: i for i, c in enumerate(codes)}
    O, C = w["Open"], w["Close"]
    U = uni.values

    fwd = {}
    for h in (1, 3, 5, 10, 20, 60):
        r = (C.shift(-h) / O.shift(-1) - 1).where(uni)
        fwd[h] = (r.sub(r.mean(axis=1), axis=0).values, r.values)

    events = []          # (strategy, t, j, h)

    def add(name, t, j, hs):
        if 0 <= t < len(idx) - 1 and U[t, j]:
            for h in hs:
                events.append((name, t, j, h))

    # ---------------------------------------------------------------- earnings
    f = pd.read_parquet(os.path.join(a.data, "fin_summary.parquet"))
    f["Code"] = f["Code"].astype(str)
    f = f[f["Code"].isin(col)]
    f = num(f, ["OP", "FOP", "FEPS", "EPS", "NP", "Eq", "ShOutFY", "TrShFY", "FDivAnn", "DivAnn"])
    f["disc"] = pd.to_datetime(f["DiscDate"])
    # the reaction session: the first trading day after the disclosure date (a release during the day reacts
    # the same day, but most come at 15:00 or later; using the next day is the conservative choice)
    f["t"] = np.searchsorted(idx.values, (f["disc"] + pd.Timedelta(days=1)).values)
    f = f[f["t"] < len(idx) - 1].sort_values(["Code", "disc", "DiscTime"])
    f["fy"] = f["CurFYSt"].astype(str)
    st = f[f["DocType"].str.contains("FinancialStatements", na=False)].copy()
    # forecast revisions: compare FOP with the previous FOP for the same fiscal year
    fc = f[f["FOP"].notna()][["Code", "fy", "t", "DocType", "FOP", "CurPerType"]].copy()
    # a full-year results release carries next year's forecast (NxFOP) under next year's start date
    f = num(f, ["NxFOP"])
    nx = f[f["NxFOP"].notna() & f["NxtFYSt"].notna()][["Code", "NxtFYSt", "t", "DocType", "NxFOP", "CurPerType"]]
    nx = nx.rename(columns={"NxtFYSt": "fy", "NxFOP": "FOP"})
    nx["fy"] = nx["fy"].astype(str)
    nx["DocType"] = "FY_next"
    fc = pd.concat([fc, nx]).sort_values(["Code", "t"], kind="stable")
    fc["prev"] = fc.groupby(["Code", "fy"])["FOP"].shift(1)
    fc["chg"] = fc["FOP"] / fc["prev"] - 1
    ok = fc["prev"] > 0
    for _, r in fc[ok].iterrows():
        j, t = col[r["Code"]], int(r["t"])
        if r["DocType"] == "EarnForecastRevision":
            if r["chg"] >= 0.05:
                add("rev_up", t, j, (5, 20, 60))
            elif r["chg"] <= -0.05:
                add("rev_down", t, j, (5, 20, 60))
        elif r["DocType"].startswith("1Q") and r["chg"] >= 0.05:
            add("q1_rev_up", t, j, (5, 20, 60))
    # results surprise + reaction
    prev = st[["Code", "CurPerType", "fy", "OP"]].copy()
    prev["fy"] = (pd.to_datetime(prev["fy"], errors="coerce") + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d")
    st["fy2"] = pd.to_datetime(st["fy"], errors="coerce").dt.strftime("%Y-%m-%d")
    prev = prev.drop_duplicates(["Code", "CurPerType", "fy"], keep="last").rename(columns={"OP": "OP_py", "fy": "fy2"})
    st = st.merge(prev, on=["Code", "CurPerType", "fy2"], how="left")
    st["g"] = st["OP"] / st["OP_py"] - 1
    Cv = C.values
    for _, r in st.iterrows():
        j, t = col[r["Code"]], int(r["t"])
        if t < 1:
            continue
        react = Cv[t, j] / Cv[t - 1, j] - 1
        if r["OP_py"] > 0 and r["g"] >= 0.2 and react >= 0.03:
            add("surprise_up", t, j, (5, 20, 60))
        if r["OP_py"] > 0 and r["g"] <= -0.2 and react <= -0.03:
            add("surprise_down", t, j, (5, 20, 60))
    # pre-earnings with an exact window: open of (t-5) to close of (t-2)
    pre = []
    for _, r in st.iterrows():
        j, t = col[r["Code"]], int(r["t"])
        s = t - 6
        if s >= 0 and U[s, j]:
            pre.append((s, j))

    # ---------------------------------------------------------------- monthly portfolios
    c = C
    first = [i for i in range(1, len(idx)) if idx[i].month != idx[i - 1].month]
    r = c / c.shift(1) - 1
    feats = {
        "mom_12_1": c.shift(21) / c.shift(252) - 1,
        "high_52w": c / w["High"].rolling(250).max(),
        "low_vol": -r.rolling(60).std(),
    }
    # fundamentals as of each day
    st2 = st.sort_values("t")
    fy = st2[st2["CurPerType"] == "FY"]
    shares = (fy["ShOutFY"] - fy["TrShFY"].fillna(0))
    fy = fy.assign(bps=fy["Eq"] / shares, roe=fy["NP"] / fy["Eq"])
    fcs = f[f["FEPS"].notna() | f["FDivAnn"].notna()][["Code", "t", "FEPS", "FDivAnn"]].sort_values("t")

    def asof(df, colname):
        m = df.dropna(subset=[colname]).drop_duplicates(["Code", "t"], keep="last")
        p = m.pivot(index="t", columns="Code", values=colname).reindex(range(len(idx))).ffill(limit=300)
        return p.reindex(columns=codes).set_axis(idx)
    bps, roe = asof(fy, "bps"), asof(fy, "roe")
    feps, dps = asof(fcs, "FEPS"), asof(fcs, "FDivAnn")
    feats["low_pbr"] = -(c / bps).where(bps > 0)
    feats["low_per"] = -(c / feps).where(feps > 0)
    feats["high_yield"] = dps / c
    feats["high_roe"] = roe.where(bps > 0)
    for name, x in feats.items():
        pct = x.where(uni).rank(axis=1, pct=True).values
        for t in first:
            for j in np.where(pct[t] >= 0.8)[0]:
                add(name, t, j, (20,))
    pb = feats["low_pbr"].where(uni).rank(axis=1, pct=True).values
    ro = feats["high_roe"].where(uni).rank(axis=1, pct=True).values
    for t in first:
        for j in np.where((pb[t] >= 0.6) & (ro[t] >= 0.6))[0]:
            add("value_quality", t, j, (20,))

    # ---------------------------------------------------------------- dividend run-up
    yld = (dps / c).values
    for y in range(2022, 2027):
        for mth in (3, 9):
            end = pd.Timestamp(y, mth, 1) + pd.offsets.MonthEnd(0)
            rec = idx[idx <= end][-1] if (idx <= end).any() else None
            if rec is None or rec < idx[0]:
                continue
            k = idx.get_loc(rec)
            last_rights = k - 2                       # T+2 settlement since 2019
            s = last_rights - 20
            if s < 1:
                continue
            for j in np.where(U[s] & (yld[s] >= 0.035))[0]:
                # signal on s-1: buy the open of s, sell the close of s-1+20, one session before the last day
                # with rights (selling on that day itself would be the same up to one session)
                events.append(("div_runup", s - 1, j, 20))

    # ---------------------------------------------------------------- score
    df = pd.DataFrame(events, columns=["strategy", "t", "j", "h"])
    ex = np.array([fwd[h][0][t, j] if h in fwd else np.nan for t, j, h in zip(df.t, df.j, df.h)])
    raw = np.array([fwd[h][1][t, j] if h in fwd else np.nan for t, j, h in zip(df.t, df.j, df.h)])
    df["ex"], df["raw"] = ex, raw
    # pre-earnings: open of s+1 to close of s+4 (the session before the release reaction)
    pr = []
    for s, j in pre:
        if s + 4 < len(idx):
            e = O.values[s + 1, j]
            x = C.values[s + 4, j]
            mk = (C.values[s + 4] / O.values[s + 1] - 1)[U[s]]
            if e == e and x == x:
                pr.append(("pre_earnings", s, j, 4, x / e - 1 - np.nanmean(mk), x / e - 1))
    df = pd.concat([df, pd.DataFrame(pr, columns=["strategy", "t", "j", "h", "ex", "raw"])], ignore_index=True)
    df = df.dropna(subset=["ex"])
    df["date"] = idx[df.t.values]
    df["net"] = df["ex"] - COST
    df["period"] = np.where(df.date < SPLIT, "IS", "OOS")
    rows = []
    for (s, h), g in df.groupby(["strategy", "h"]):
        rec = {"strategy": s, "h": h}
        for p in ("IS", "OOS"):
            x = g[g.period == p]
            if len(x) < 20:
                continue
            mon = x.groupby(x.date.dt.to_period("M"))["ex"].mean()
            tt = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon))) if len(mon) > 2 else np.nan
            short = s in ("rev_down", "surprise_down")
            rec.update({"n_" + p: len(x), "ex_" + p: x.ex.mean(), "net_" + p: (-x.ex.mean() if short else x.ex.mean())
                        - COST, "t_" + p: tt, "win_" + p: (x.ex > 0).mean(), "raw_" + p: x.raw.mean()})
        rows.append(rec)
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "catalog_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    show = res.copy()
    for k in show.columns:
        if k.startswith(("ex_", "net_", "win_", "raw_")):
            show[k] = (100 * show[k]).round(2)
    print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
