#!/usr/bin/env python3
"""The value screen over 10 years: Yahoo daily bars (research/fetch_yahoo.py, 2016-12 ..) with J-Quants
statements (from 2016-10). Win rates, year by year, drawdowns.

    python3 research/value10y.py --yf /home/user/yf_data --jq /home/user/jq_data

Score on the first session of each month (all known at that close):
  earnings yield  this year's forecast EPS / price
  book / price    equity per share from the latest full-year results / price
  dividend yield  this year's forecast dividend / price
  each ranked among the day's universe, averaged over the ones available.
Universe: price 100 yen+, 20-day average trading value 100 million yen+.
Hold: buy the next open, sell at the close 20 sessions later; total return (dividends included, Yahoo's
adjusted close). Market = the equal-weighted universe over the same window. Cost 0.2 % a month.
Per-share figures are put on Yahoo's split-adjusted basis (divided by the splits after the disclosure).
Yahoo only has stocks listed today: delisted stocks are missing (compare with research/value_check.py on
J-Quants, which has them, over 2022-2026).
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

COST = 0.002


def wide(df, col):
    return df.pivot(index="date", columns="code", values=col)


def load_panel(yf_dir, jq_dir):
    """Prices (wide, by date x code), the liquidity universe and the value score. Returns a dict."""
    y = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(yf_dir, "yf_*.parquet"))))
    y = y.drop_duplicates(["date", "code"])
    C, AC, O, V, SP = (wide(y, k) for k in ("Close", "AdjClose", "Open", "Volume", "Splits"))
    idx, codes = C.index, list(C.columns)
    sp = SP.fillna(0).replace(0, 1.0)
    F = sp[::-1].cumprod()[::-1].shift(-1).fillna(1.0)          # splits after each day
    raw = C * F
    nxt = O.shift(-1).notna()
    nxt.iloc[-1] = C.iloc[-1].notna()                              # the latest session: the buy is tomorrow
    uni = (raw >= 100) & ((C * V).rolling(20).mean() >= 1e8) & nxt

    f = pd.read_parquet(os.path.join(jq_dir, "fin_summary.parquet"))
    f["Code"] = f["Code"].astype(str)
    f = f[f["Code"].isin(set(codes))]
    for c in ("FEPS", "FDivAnn", "Eq", "ShOutFY", "TrShFY"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f["t"] = np.searchsorted(idx.values, (pd.to_datetime(f["DiscDate"]) + pd.Timedelta(days=1)).values)
    f = f[f["t"] < len(idx)]
    fy = f[f["DocType"].str.contains("FinancialStatements", na=False) & (f["CurPerType"] == "FY")]
    fy = fy.assign(bps=fy["Eq"] / (fy["ShOutFY"] - fy["TrShFY"].fillna(0)))

    def asof(df, col):
        m = df.dropna(subset=[col]).drop_duplicates(["Code", "t"], keep="last")
        p = m.pivot(index="t", columns="Code", values=col)
        # put on the split-adjusted basis of the disclosure day
        Fd = pd.DataFrame({c: F[c].values[p.index] for c in p.columns}, index=p.index)
        p = p / Fd
        return p.reindex(range(len(idx))).ffill(limit=300).set_axis(idx).reindex(columns=codes)

    ep = (asof(f, "FEPS") / C).where(lambda x: x > 0)
    bp = (asof(fy, "bps") / C).where(lambda x: x > 0)
    dy = asof(f, "FDivAnn") / C
    ranks = [x.where(uni).rank(axis=1, pct=True) for x in (ep, bp, dy)]
    cnt = sum(r.notna().astype(int) for r in ranks)
    score = sum(r.fillna(0) for r in ranks) / cnt.where(cnt >= 2)

    master = pd.read_parquet(os.path.join(jq_dir, "master.parquet")).drop_duplicates("Code", keep="last")
    big = pd.Series({c: c in set(master[master.ScaleCat.isin(["TOPIX Core30", "TOPIX Large70", "TOPIX Mid400"])]
                                 .Code.astype(str)) for c in codes})
    names = dict(zip(master.Code.astype(str), master.CoName))

    return dict(C=C, AC=AC, O=O, V=V, F=F, raw=raw, uni=uni, f=f, fy=fy, asof=asof, ep=ep, bp=bp, dy=dy,
                score=score, big=big, names=names, idx=idx, codes=codes, master=master)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--yf", default="/home/user/yf_data")
    ap.add_argument("--jq", default="/home/user/jq_data")
    a = ap.parse_args(argv)
    P_ = load_panel(a.yf, a.jq)
    C, AC, O, uni, score, big, names, idx = (P_[k] for k in ("C", "AC", "O", "uni", "score", "big", "names", "idx"))
    adj = AC / C                                                   # dividend adjustment factor
    first = [i for i in range(1, len(idx) - 21) if idx[i].month != idx[i - 1].month and idx[i] >= pd.Timestamp("2017-01-01")]
    rows, picks = [], []
    for t in first:
        u = uni.iloc[t]
        entry = O.iloc[t + 1] * adj.iloc[t + 1]
        r_tot = (AC.iloc[t + 20] / entry - 1)[u]
        r_px = (C.iloc[t + 20] / O.iloc[t + 1] - 1)[u]
        s = score.iloc[t][u].dropna()
        r_tot, r_px = r_tot.reindex(s.index), r_px.reindex(s.index)
        ok = r_tot.notna()
        s, r_tot, r_px = s[ok], r_tot[ok], r_px[ok]
        if len(s) < 200:
            continue
        mkt, mkt_px = r_tot.mean(), r_px.mean()
        top = s.nlargest(30).index
        q5 = s >= s.quantile(0.8)
        q1 = s <= s.quantile(0.2)
        b = big.reindex(s.index).fillna(False)
        btop = s[b].nlargest(30).index
        rows.append(dict(date=idx[t], n=len(s), mkt=mkt, top30=r_tot[top].mean(), q5=r_tot[q5].mean(),
                         q1=r_tot[q1].mean(), big_mkt=r_tot[b].mean(), big_top30=r_tot[btop].mean(),
                         top30_px=r_px[top].mean(), mkt_px=mkt_px))
        for c in top:
            picks.append((idx[t], c, r_tot[c], r_tot[c] - mkt))
    d = pd.DataFrame(rows).set_index("date")
    P = pd.DataFrame(picks, columns=["date", "code", "ret", "ex"])

    def stats(x, label):
        print("  %-28s %+.2f%%/month  t %+.1f  months ahead %d/%d (%.0f%%)" % (
            label, 100 * x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), (x > 0).sum(), len(x),
            100 * (x > 0).mean()))
    print("%d months, %s .. %s, %d stocks on average in the universe" % (len(d), d.index[0].date(),
                                                                        d.index[-1].date(), d.n.mean()))
    print("excess over the market (total return, before costs):")
    stats(d.top30 - d.mkt, "top 30")
    stats(d.q5 - d.mkt, "top fifth")
    stats(d.big_top30 - d.big_mkt, "TOPIX 500, top 30")
    stats(d.q1 - d.mkt, "bottom fifth (expensive)")
    stats(d.top30_px - d.mkt_px, "top 30, price only")
    print("\nwin rates of the top 30, stock by stock (%d holdings of 20 sessions):" % len(P))
    print("  made money %.1f%%, beat the market %.1f%%, average %+.2f%%, median %+.2f%%" % (
        100 * (P.ret > 0).mean(), 100 * (P.ex > 0).mean(), 100 * P.ret.mean(), 100 * P.ret.median()))
    print("  portfolio (30 stocks) made money in %d/%d months (%.0f%%)" % (
        (d.top30 > 0).sum(), len(d), 100 * (d.top30 > 0).mean()))
    print("\nby year (top 30 vs market, total return over the months held):")
    for yr, g in d.groupby(d.index.year):
        p = (1 + g.top30 - COST).prod() - 1
        m = (1 + g.mkt).prod() - 1
        print("  %d  top 30 %+6.1f%%  market %+6.1f%%  difference %+6.1f%%  months ahead %d/%d" % (
            yr, 100 * p, 100 * m, 100 * (p - m), (g.top30 > g.mkt).sum(), len(g)))
    eq = (1 + d.top30 - COST).cumprod()
    mk = (1 + d.mkt).cumprod()
    rel = eq / mk
    print("\nwhole period: top 30 x%.2f, market x%.2f; worst drawdown top 30 %.0f%%, market %.0f%%; "
          "worst stretch behind the market %.0f%%" % (eq.iloc[-1], mk.iloc[-1], 100 * (eq / eq.cummax() - 1).min(),
                                                     100 * (mk / mk.cummax() - 1).min(),
                                                     100 * (rel / rel.cummax() - 1).min()))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "value10y_monthly.csv"))
    last = score.iloc[-2][uni.iloc[-2]].dropna().nlargest(30)
    print("\ncurrent top 30 (%s): %s" % (idx[-2].date(), ", ".join("%s %s" % (c[:4], names.get(c, ""))
                                                                  for c in last.index)))


if __name__ == "__main__":
    main()
