#!/usr/bin/env python3
"""Deeper look at the value result in research/catalog.py: by year, by size, sector-neutral, and as a
concentrated 30-stock portfolio (the kind a person can actually hold), monthly rebalanced.

    python3 research/value_check.py --data /home/user/jq_data
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

COST = 0.002


def asof(df, colname, idx, codes):
    m = df.dropna(subset=[colname]).drop_duplicates(["Code", "t"], keep="last")
    p = m.pivot(index="t", columns="Code", values=colname).reindex(range(len(idx))).ffill(limit=300)
    return p.reindex(columns=codes).set_axis(idx)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    a = ap.parse_args(argv)
    w, names = lab.load(a.data)
    uni = lab.universe(w)
    idx, codes = w["Close"].index, list(w["Close"].columns)
    C, O = w["Close"], w["Open"]
    f = pd.read_parquet(os.path.join(a.data, "fin_summary.parquet"))
    f["Code"] = f["Code"].astype(str)
    f = f[f["Code"].isin(set(codes))]
    for c in ("FEPS", "FDivAnn", "Eq", "NP", "ShOutFY", "TrShFY"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f["t"] = np.searchsorted(idx.values, (pd.to_datetime(f["DiscDate"]) + pd.Timedelta(days=1)).values)
    fy = f[f["DocType"].str.contains("FinancialStatements", na=False) & (f["CurPerType"] == "FY")]
    fy = fy.assign(bps=fy["Eq"] / (fy["ShOutFY"] - fy["TrShFY"].fillna(0)), roe=fy["NP"] / fy["Eq"])
    feps = asof(f, "FEPS", idx, codes)
    dps = asof(f, "FDivAnn", idx, codes)
    bps = asof(fy, "bps", idx, codes)
    ep = (feps / C).where(feps > 0)            # earnings yield
    bp = (bps / C).where(bps > 0)
    dy = dps / C
    uni_s = uni.copy()
    uni_s.iloc[-1] = uni.iloc[-2]            # the last day has no next open yet: rank it on the day before's universe
    score = sum(x.where(uni_s).rank(axis=1, pct=True) for x in (ep, bp, dy)) / 3   # composite value
    master = pd.read_parquet(os.path.join(a.data, "master.parquet")).drop_duplicates("Code", keep="last")
    mi = master.set_index(master["Code"].astype(str))
    big = pd.Series({c: mi.ScaleCat.get(c, "") in ("TOPIX Core30", "TOPIX Large70", "TOPIX Mid400") for c in codes})
    sec = pd.Series({c: mi.S17Nm.get(c, "?") for c in codes})

    first = [i for i in range(1, len(idx) - 21) if idx[i].month != idx[i - 1].month]
    rows = []
    for t in first:
        r = (C.iloc[t + 20] / O.iloc[t + 1] - 1)[uni.iloc[t]]
        s = score.iloc[t][uni.iloc[t]].dropna()
        r = r.reindex(s.index).dropna()
        s = s.reindex(r.index)
        mkt = r.mean()
        q5 = s >= s.quantile(0.8)
        top30 = s.nlargest(30).index
        b = big.reindex(s.index)
        # sector-neutral: top fifth within each sector
        sn = s.groupby(sec.reindex(s.index)).transform(lambda x: x >= x.quantile(0.8))
        b30 = s[b].nlargest(30).index
        rows.append(dict(date=idx[t], mkt=mkt, q5=r[q5].mean() - mkt, top30=r[top30].mean() - mkt,
                         big_q5=r[b & q5].mean() - r[b].mean(), small_q5=r[~b & q5].mean() - r[~b].mean(),
                         sector_neutral=r[sn.astype(bool)].mean() - mkt, big_top30=r[b30].mean() - r[b].mean(),
                         q1=r[s <= s.quantile(0.2)].mean() - mkt))
    d = pd.DataFrame(rows).set_index("date")
    print("composite value (earnings yield + book/price + dividend yield), monthly, excess vs the universe,"
          " before costs:")
    for k in ("q5", "top30", "big_q5", "small_q5", "sector_neutral", "big_top30", "q1"):
        x = d[k].dropna()
        print("  %-15s mean %+.2f%%/month  t %+.1f  months up %d/%d" % (
            k, 100 * x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), (x > 0).sum(), len(x)))
    print("\nby year (top30 / q5 / big_top30, %/month):")
    for y, g in d.groupby(d.index.year):
        print("  %d  %+.2f  %+.2f  %+.2f  (%d months)" % (y, 100 * g.top30.mean(), 100 * g.q5.mean(),
                                                         100 * g.big_top30.mean(), len(g)))
    cum = (1 + d.top30 + d.mkt - COST).prod(), (1 + d.mkt).prod()
    print("\ntop 30 held monthly, 0.2%% cost per month: x%.2f vs the universe x%.2f over %d months" % (
        cum[0], cum[1], len(d)))
    last = score.iloc[-1][uni.iloc[-2]].dropna().nlargest(30)     # the last day has no next open yet
    print("\ncurrent top 30 (%s):" % idx[-1].date())
    print(", ".join("%s %s" % (c[:4], names.get(c, "")) for c in last.index))


if __name__ == "__main__":
    main()
