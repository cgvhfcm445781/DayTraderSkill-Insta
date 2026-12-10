#!/usr/bin/env python3
"""Day-by-day simulation of the monthly value portfolio, to test ways of losing less.

    python3 research/value_daily.py            # base, low-beta and low-volatility books
    python3 research/value_daily.py selection  # sector-neutral ways of choosing
    python3 research/value_daily.py final      # the comparison in LOSE_LESS.md

Every month (first session) the portfolio picks its stocks with what is known at that close, buys at the
next open and holds until the next month's buy. Stocks are equally weighted at the buy and then drift.
On top of the stocks, a rule sets how much is invested each day ("exposure", decided at the previous close
and traded at that close: 1306, the TOPIX ETF, or a TOPIX future is used to add or remove market exposure;
cash earns nothing). Costs: 0.2 % per monthly rotation of the stocks, 0.05 % per unit of exposure changed.

Periods: 2018-2021 (rules are chosen here) and 2022-2026 (checked here, never used to choose).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from value10y import load_panel  # noqa: E402
from value_lab import etf_series  # noqa: E402

YF, JQ = "/home/user/yf_data", "/home/user/jq_data"
SPLIT = pd.Timestamp("2022-01-01")
START = pd.Timestamp("2018-01-01")


class World:
    def __init__(self):
        P = load_panel(YF, JQ)
        self.P = P
        self.idx = P["idx"]
        AC, C, O = P["AC"], P["C"], P["O"]
        self.adj = AC / C
        self.ret = AC.pct_change()                      # close to close, dividends in
        self.ret_open = AC / (O * self.adj) - 1          # open to close on the buy day
        ix = pd.read_parquet(os.path.join(YF, "index.parquet"))
        self.tp = etf_series(ix, "1306.T").reindex(self.idx).ffill()
        self.mret = self.tp.pct_change().fillna(0)
        lr = np.log(AC).diff()
        self.vol60 = lr.rolling(60).std()
        tlr = np.log(self.tp).diff()
        self.beta = lr.rolling(120).cov(tlr).div(tlr.rolling(120).var(), axis=0)
        self.first = [i for i in range(1, len(self.idx) - 1)
                      if self.idx[i].month != self.idx[i - 1].month and self.idx[i] >= START]

    def stock_returns(self, pick, n=30):
        """Daily return of the stock book (fully invested), and the holdings by month.
        pick(t) -> list of codes chosen at the close of session t."""
        idx = self.idx
        out = pd.Series(0.0, index=idx)
        gaps = pd.Series(0.0, index=idx)
        held = {}
        firsts = self.first + [len(idx) - 1]
        for a, b in zip(firsts[:-1], firsts[1:]):
            codes = pick(a)
            if len(codes) == 0:
                continue
            held[idx[a]] = codes
            # buy at open a+1, hold to close b, sell at open b+1 (where the next book is bought)
            seg = self.ret.iloc[a + 2:b + 1][codes].fillna(0)
            first_day = self.ret_open.iloc[a + 1][codes].fillna(0)
            g = pd.concat([first_day.to_frame().T, seg])
            wealth = (1 + g).cumprod()
            port = wealth.mean(axis=1)
            r = port.pct_change()
            r.iloc[0] = port.iloc[0] - 1
            out.iloc[a + 1:b + 1] = r.values
            # the sale at the next open: from close b to open b+1
            if b + 1 < len(idx):
                gap = (self.P["O"].iloc[b + 1][codes] * self.adj.iloc[b + 1][codes]
                       / self.P["AC"].iloc[b][codes] - 1).fillna(0)
                w = wealth.iloc[-1] / wealth.iloc[-1].sum()
                gaps.iloc[b + 1] = float((w * gap).sum())
            out.iloc[a + 1] -= 0.002                         # rotation cost
        out = (1 + out) * (1 + gaps) - 1                     # day b+1: overnight to the sale, then the new book
        return out, held


def stats(r, label, show=True):
    """r: daily returns. Prints per period: monthly win rate, worst month, max drawdown, multiple, return in
    months when TOPIX fell."""
    res = {}
    for name, lo, hi in (("2018-21", START, SPLIT), ("2022-26", SPLIT, pd.Timestamp("2100-01-01"))):
        x = r[(r.index >= lo) & (r.index < hi)]
        mo = (1 + x).groupby(x.index.to_period("M")).prod() - 1
        eq = (1 + x).cumprod()
        res[name] = dict(mean=mo.mean(), pos=(mo > 0).mean(), worst=mo.min(), mdd=(eq / eq.cummax() - 1).min(),
                         mult=eq.iloc[-1], months=mo)
    if show:
        print("%-40s " % label + " | ".join(
            "%s: %+.2f%%/mo win %3.0f%% worst %+5.1f%% maxDD %+5.1f%% x%.2f" % (
                k, 100 * v["mean"], 100 * v["pos"], 100 * v["worst"], 100 * v["mdd"], v["mult"])
            for k, v in res.items()))
    return res


def main():
    W = World()
    P = W.P
    score, uni = P["score"], P["uni"]

    def top(n=30, filt=None):
        def pick(t):
            s = score.iloc[t][uni.iloc[t]].dropna()
            if filt is not None:
                s = s[filt(t, s.index)]
            return list(s.nlargest(n).index)
        return pick

    book, held = W.stock_returns(top())
    m = W.mret
    stats(m, "TOPIX ETF")
    stats(book, "value top 30")
    print()
    # stock choice: low beta / low volatility among the cheap stocks
    lowb = lambda t, c: (W.beta.iloc[t][c] <= W.beta.iloc[t][uni.iloc[t]].median()).values  # noqa: E731
    lowv = lambda t, c: (W.vol60.iloc[t][c] <= W.vol60.iloc[t][uni.iloc[t]].median()).values  # noqa: E731
    b_lowb, _ = W.stock_returns(top(filt=lowb))
    b_lowv, _ = W.stock_returns(top(filt=lowv))
    stats(b_lowb, "value top 30 among low-beta half")
    stats(b_lowv, "value top 30 among low-vol half")


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def apply_exposure(book, mret, e, mode="scale"):
    """e: exposure decided at each close (index = date), used from the next day.
    scale: part of the stocks is sold or bought with margin (cost 0.1 % per unit changed);
    hedge: the stocks are kept and 1 - e of TOPIX is sold short (future or 1306, cost 0.05 % per unit)."""
    e = e.reindex(book.index).ffill().fillna(1.0)
    ch = e.diff().abs().fillna(0)
    el = e.shift(1).fillna(1.0)
    if mode == "scale":
        return el * book - ch * 0.001
    return book - (1 - el) * mret - ch * 0.0005


def exposure_rules(W, book):
    tp, m = W.tp, W.mret
    vol20 = m.rolling(20).std() * np.sqrt(250)
    r20 = tp / tp.shift(20) - 1
    r5 = tp / tp.shift(5) - 1
    eq = (1 + book).cumprod()
    R = {}
    R["vol target 15%"] = (0.15 / vol20).clip(0.3, 1.0)
    R["vol target 20% (max 1.3)"] = (0.20 / vol20).clip(0.3, 1.3)
    R["TOPIX above 50-day line, else 50%"] = pd.Series(np.where(tp > tp.rolling(50).mean(), 1.0, 0.5), tp.index)
    dd = eq / eq.rolling(60, min_periods=1).max() - 1
    R["book down 8% from 60-day high: 50%"] = pd.Series(np.where(dd < -0.08, 0.5, 1.0), eq.index)
    dip = (r20 < -0.05).astype(float).rolling(20, min_periods=1).max()
    R["130% for 20 days after TOPIX -5%/20d"] = 1.0 + 0.3 * dip
    R["80%, 120% after TOPIX -5%/20d"] = 0.8 + 0.4 * dip
    crash = (r5 < -0.05).astype(float).rolling(5, min_periods=1).max()
    R["50% for 5 days after TOPIX -5%/5d"] = 1.0 - 0.5 * crash
    return R


def run_rules():
    W = World()
    P = W.P
    score, uni = P["score"], P["uni"]

    def pick(t):
        return list(score.iloc[t][uni.iloc[t]].dropna().nlargest(30).index)
    book, _ = W.stock_returns(pick)
    stats(book, "value top 30 (base)")
    for name, e in exposure_rules(W, book).items():
        for mode in ("scale", "hedge"):
            stats(apply_exposure(book, W.mret, e, mode), "%s [%s]" % (name, mode))
    return W, book


def sector_map(P):
    m = P["master"]
    s = dict(zip(m.Code.astype(str), m.S17.astype(str)))
    return pd.Series({c: s.get(c, "99") for c in P["codes"]})


def run_selection():
    """Ways of choosing the stocks, each fully invested."""
    W = World()
    P = W.P
    score, uni, ep, bp, dy = P["score"], P["uni"], P["ep"], P["bp"], P["dy"]
    sec = sector_map(P)
    ok_sec = sec[sec != "99"]

    def base(t):
        return list(score.iloc[t][uni.iloc[t]].dropna().nlargest(30).index)

    def per_sector(k):
        def pick(t):
            s = score.iloc[t][uni.iloc[t]].dropna()
            s = s[s.index.isin(ok_sec.index)]
            return list(s.groupby(sec.reindex(s.index)).nlargest(k).index.get_level_values(-1))
        return pick

    # value measured against the stock's own sector
    def rel_score(t):
        u = uni.iloc[t]
        g = sec[u[u].index]
        rs = []
        for x in (ep, bp, dy):
            v = x.iloc[t][u[u].index]
            rs.append(v.groupby(g).rank(pct=True))
        cnt = sum(r.notna().astype(int) for r in rs)
        return (sum(r.fillna(0) for r in rs) / cnt.where(cnt >= 2)).dropna()

    def sector_relative(n, cap=None, lowbeta=False):
        def pick(t):
            s = rel_score(t)
            s = s[s.index.isin(ok_sec.index)]
            if lowbeta:
                b = W.beta.iloc[t]
                s = s[(b.reindex(s.index) <= b[uni.iloc[t]].median()).values]
            s = s.sort_values(ascending=False)
            if cap:
                out, cnt = [], {}
                for c in s.index:
                    k = sec[c]
                    if cnt.get(k, 0) < cap:
                        out.append(c)
                        cnt[k] = cnt.get(k, 0) + 1
                    if len(out) == n:
                        break
                return out
            return list(s.index[:n])
        return pick

    def capped(n, cap):
        def pick(t):
            s = score.iloc[t][uni.iloc[t]].dropna().sort_values(ascending=False)
            s = s[s.index.isin(ok_sec.index)]
            out, cnt = [], {}
            for c in s.index:
                k = sec[c]
                if cnt.get(k, 0) < cap:
                    out.append(c)
                    cnt[k] = cnt.get(k, 0) + 1
                if len(out) == n:
                    break
            return out
        return pick

    variants = {
        "base top 30": base,
        "top 2 per sector (~34)": per_sector(2),
        "top 30, at most 3 per sector": capped(30, 3),
        "sector-relative value, top 30": sector_relative(30),
        "sector-relative, at most 3 per sector": sector_relative(30, cap=3),
        "sector-relative, cap 3, low-beta half": sector_relative(30, cap=3, lowbeta=True),
        "top 60, at most 5 per sector": capped(60, 5),
    }
    books = {}
    for k, f in variants.items():
        books[k], _ = W.stock_returns(f)
        stats(books[k], k)
    return W, books


def run_final():
    """The comparison in research/LOSE_LESS.md: the current screen, TOPIX 500 only, and the adopted rule
    (value_pick.py), by year and in months when TOPIX fell; then the walk-forward check of the simulation."""
    from value_pick import pick as adopted, simulate
    W = World()
    P = W.P
    score, uni, big = P["score"], P["uni"], P["big"]
    bigs = set(big[big].index)
    books, held = {}, None
    books["all stocks, value top 30 (before)"], _ = W.stock_returns(
        lambda t: list(score.iloc[t][uni.iloc[t]].dropna().nlargest(30).index))
    books["TOPIX 500, value top 30"], _ = W.stock_returns(
        lambda t: list(score.iloc[t][uni.iloc[t]].dropna().loc[lambda s: s.index.isin(bigs)].nlargest(30).index))
    books["adopted: 15 defensive + 15 other"], held = W.stock_returns(lambda t: adopted(P, t))
    books["TOPIX ETF"] = W.mret
    for k, r in books.items():
        stats(r, k)
    yr = pd.DataFrame({k: (1 + r[r.index >= START]).groupby(r[r.index >= START].index.year).prod() - 1
                       for k, r in books.items()})
    print("\nby year (%):")
    print((100 * yr.T).round(1).to_string())
    mo = pd.DataFrame({k: (1 + r).groupby(r.index.to_period("M")).prod() - 1 for k, r in books.items()})
    mo = mo[mo.index >= pd.Period(START, "M")]
    dn = mo["TOPIX ETF"] < 0
    early = mo.index < pd.Period(SPLIT, "M")
    print("\naverage month when TOPIX fell / rose (2018-21 | 2022-26):")
    for k in books:
        print("  %-36s fell %+5.2f%% | %+5.2f%%   rose %+5.2f%% | %+5.2f%%" % (
            k, 100 * mo[k][dn & early].mean(), 100 * mo[k][dn & ~early].mean(),
            100 * mo[k][~dn & early].mean(), 100 * mo[k][~dn & ~early].mean()))
    # the simulation, month by month, with only what was known then
    book = books["adopted: 15 defensive + 15 other"]
    rows = []
    for t in W.first:
        d = W.idx[t]
        if d not in held or t + 21 >= len(W.idx):
            continue
        port = simulate(W.ret.iloc[max(1, t - 499):t + 1], held[d], sims=4000)
        real = (1 + book.iloc[t + 1:t + 21]).prod() - 1
        rows.append((np.quantile(port, 0.05), np.quantile(port, 0.01), (port < 0).mean(), real))
    F = pd.DataFrame(rows, columns=["q05", "q01", "p_loss", "real"])
    print("\nsimulation, %d months: worse than its 1-in-20 loss %.1f%% of months (5%% expected), "
          "worse than its 1-in-100 loss %.1f%% (1%% expected)" % (
              len(F), 100 * (F.real < F.q05).mean(), 100 * (F.real < F.q01).mean()))
    lo, hi = F[F.p_loss < F.p_loss.median()], F[F.p_loss >= F.p_loss.median()]
    print("  months it called riskier lost %.0f%% of the time, the others %.0f%%" % (
        100 * (hi.real < 0).mean(), 100 * (lo.real < 0).mean()))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "selection":
    run_selection()
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "final":
    run_final()
