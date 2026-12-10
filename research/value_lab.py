#!/usr/bin/env python3
"""Builds the stock-month table behind the work on losing less with the value screen.

    python3 research/value_lab.py            # writes /home/user/yf_data/lab.parquet (not in the repo)

One row per stock and month (first session of each month, 2017-02 .. 2026-11, liquid universe), with what
was known at that close and what happened over the next 20 sessions (buy at the next open, sell at the close
20 sessions later, dividends included):
  ret, ex (ret minus the equal-weighted universe), low (worst low inside the month, from the entry),
  close path is kept as path_<k> for k = 1..20 sessions, to test stops.
Stock features: value score and its parts, volatility, beta, trends, distance from highs, forecast revisions,
profit growth, quality, margin buying (信用買残), size.
Market features (same for every stock that month): TOPIX trend, its recent fall, its volatility, breadth.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from value10y import load_panel  # noqa: E402

H = 20


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--yf", default="/home/user/yf_data")
    ap.add_argument("--jq", default="/home/user/jq_data")
    ap.add_argument("--out", default="/home/user/yf_data/lab.parquet")
    a = ap.parse_args(argv)
    P = load_panel(a.yf, a.jq)
    C, AC, O, V, F, raw, uni, f, fy, asof, idx, codes = (
        P[k] for k in ("C", "AC", "O", "V", "F", "raw", "uni", "f", "fy", "asof", "idx", "codes"))
    import glob
    lo = pd.concat(pd.read_parquet(p, columns=["date", "code", "Low"]) for p in
                   sorted(glob.glob(os.path.join(a.yf, "yf_*.parquet")))).drop_duplicates(["date", "code"])
    L = lo.pivot(index="date", columns="code", values="Low").reindex(index=idx, columns=codes)
    adj = AC / C

    # ---- stock features (daily, wide)
    lr = np.log(AC).diff()
    vol60 = lr.rolling(60).std()
    ix = pd.read_parquet(os.path.join(a.yf, "index.parquet"))
    tp = etf_series(ix, "1306.T").reindex(idx).ffill()
    tlr = np.log(tp).diff()
    beta = lr.rolling(120).cov(tlr).div(tlr.rolling(120).var(), axis=0)
    ma200 = AC.rolling(200).mean()
    feats = dict(
        vol60=vol60, beta=beta,
        r20=AC / AC.shift(20) - 1, r60=AC / AC.shift(60) - 1, mom=AC.shift(21) / AC.shift(250) - 1,
        dist200=AC / ma200 - 1, dd52=C / C.rolling(250).max() - 1,
        turn=(C * V).rolling(20).mean() / (C * V).rolling(250).mean(),
    )
    # forecasts and revisions
    for c in ("FEPS", "FOP", "FSales", "OP", "NP", "Eq", "TA", "CFO", "Sales", "FDivAnn", "DivAnn"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    g = f.dropna(subset=["FEPS"]).sort_values(["Code", "t"])
    g["prev"] = g.groupby(["Code", "CurFYEn"])["FEPS"].shift(1)
    g["rev"] = np.where(g["prev"].abs() > 0, (g["FEPS"] - g["prev"]) / g["prev"].abs(), np.nan)
    rev = asof(g.assign(rev=g["rev"] * F_at(F, g)), "rev")   # ratio: undo the per-share scaling in asof
    feats["rev"] = rev
    gd = f.dropna(subset=["FDivAnn"]).sort_values(["Code", "t"])
    gd["prevd"] = gd.groupby(["Code", "CurFYEn"])["FDivAnn"].shift(1)
    gd["drev"] = np.sign(gd["FDivAnn"] - gd["prevd"])
    feats["div_rev"] = asof(gd.assign(drev=gd["drev"] * F_at(F, gd)), "drev")
    fyx = fy.copy()
    for c in ("OP", "NP", "Eq", "TA", "CFO", "Sales"):
        fyx[c] = pd.to_numeric(fyx[c], errors="coerce")
    one = lambda df, col: asof(df.assign(**{col: df[col] * F_at(F, df)}), col)  # noqa: E731  (no per-share scaling)
    op_fy = one(fyx, "OP")
    fop = one(f.dropna(subset=["FOP"]), "FOP")
    feats["op_growth"] = (fop - op_fy) / op_fy.abs().where(op_fy.abs() > 0)
    feats["roe"] = one(fyx, "NP") / one(fyx, "Eq")
    feats["eq_ratio"] = one(fyx, "Eq") / one(fyx, "TA")
    feats["cfo_pos"] = (one(fyx, "CFO") > 0).astype(float).where(one(fyx, "CFO").notna())
    feats["opm"] = fop / one(f.dropna(subset=["FSales"]), "FSales")
    sh = one(fyx.assign(sh=pd.to_numeric(fyx["ShOutFY"], errors="coerce")), "sh")
    feats["mcap"] = np.log(raw * sh)
    # margin buying, weekly; usable two business days after the record date
    m = pd.read_parquet(os.path.join(a.jq, "margin.parquet"))
    m["Code"] = m["Code"].astype(str)
    m = m[m.Code.isin(set(codes))]
    m["t"] = np.searchsorted(idx.values, (pd.to_datetime(m["Date"]) + pd.offsets.BDay(3)).values)
    m = m[m.t < len(idx)]
    for c in ("LongVol", "ShrtVol"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    mm = m.drop_duplicates(["Code", "t"], keep="last")
    lv = mm.pivot(index="t", columns="Code", values="LongVol").reindex(range(len(idx))).ffill(limit=15)
    sv = mm.pivot(index="t", columns="Code", values="ShrtVol").reindex(range(len(idx))).ffill(limit=15)
    lv, sv = (x.set_axis(idx).reindex(columns=codes) for x in (lv, sv))
    # margin volumes are in shares on the day's basis: put them on Yahoo's split-adjusted share basis
    feats["margin_days"] = (lv * F) / V.rolling(20).mean()
    feats["margin_ratio"] = lv / sv.where(sv > 0)
    feats["margin_chg"] = lv / lv.shift(20) - 1

    # ---- market features
    br = (AC > ma200).where(uni).mean(axis=1)
    mk = pd.DataFrame(dict(
        m_dist200=tp / tp.rolling(200).mean() - 1, m_r20=tp / tp.shift(20) - 1, m_r60=tp / tp.shift(60) - 1,
        m_vol20=tlr.rolling(20).std() * np.sqrt(250), m_breadth=br,
        m_dist10m=tp / tp.rolling(210).mean() - 1))

    first = [i for i in range(250, len(idx) - H - 1) if idx[i].month != idx[i - 1].month]
    rows = []
    for t in first:
        u = uni.iloc[t] & P["score"].iloc[t].notna()
        cs = u[u].index
        entry = (O.iloc[t + 1] * adj.iloc[t + 1])[cs]
        path = AC.iloc[t + 1:t + H + 1][cs].div(entry) - 1                     # close after k sessions
        lowp = (L.iloc[t + 1:t + H + 1][cs] * adj.iloc[t + 1:t + H + 1][cs]).div(entry) - 1
        ok = path.iloc[-1].notna() & entry.notna()
        cs = cs[ok.values]
        if len(cs) < 200:
            continue
        r = path.iloc[-1][cs]
        d = pd.DataFrame(dict(date=idx[t], code=cs, ret=r.values, ex=(r - r.mean()).values,
                              low=lowp[cs].min().values, score=P["score"].iloc[t][cs].values,
                              ep=P["ep"].iloc[t][cs].values, bp=P["bp"].iloc[t][cs].values,
                              dy=P["dy"].iloc[t][cs].values,
                              open_gap=(O.iloc[t + 1][cs] / C.iloc[t][cs] - 1).values))
        d["rank"] = d["score"].rank(ascending=False)
        for k, w in feats.items():
            d[k] = w.iloc[t][cs].values
        for k in mk.columns:
            d[k] = mk[k].iloc[t]
        d["m_ret"] = (tp.iloc[t + H] / (tp.iloc[t + 1]) - 1)       # TOPIX ETF over the month (from next close)
        pa = path[cs].T
        for k in (1, 3, 5, 10, 15, 20):
            d["path_%d" % k] = pa.iloc[:, k - 1].values
        rows.append(d)
    lab = pd.concat(rows, ignore_index=True)
    lab["big"] = lab.code.map(P["big"]).fillna(False)
    lab.to_parquet(a.out, index=False)
    print("%d rows, %d months, %s .. %s" % (len(lab), lab.date.nunique(), lab.date.min().date(), lab.date.max().date()))


def etf_series(ix, code):
    """Total-return series of an ETF. Yahoo mixes pre- and post-split prices for a few days around a split:
    a daily move that a split ratio explains is put back on one basis."""
    g = ix[ix.code == code].set_index("date").sort_index()
    r = g["AdjClose"].pct_change()
    splits = [s for s in g["Splits"].fillna(0).unique() if s > 1]
    for s in splits:
        for k in r.index[r.abs() > 0.5]:
            x = 1 + r[k]
            r[k] = min((x, x * s, x / s), key=lambda v: abs(np.log(v))) - 1
    return (1 + r.fillna(0)).cumprod() * g["AdjClose"].iloc[0]


def F_at(F, df):
    """The split factor on each row's disclosure day: multiply a ratio by it so that asof's division undoes it."""
    cols = {c: i for i, c in enumerate(F.columns)}
    arr = F.values
    j = df["Code"].map(cols)
    out = np.full(len(df), np.nan)
    ok = j.notna().values
    out[ok] = arr[df["t"].values[ok], j.values[ok].astype(int)]
    return out


if __name__ == "__main__":
    main()
