#!/usr/bin/env python3
"""Pattern lab: backtest daily chart patterns on TSE stocks with J-Quants daily bars.

    python3 research/pattern_lab.py --data /path/to/data_jq            # all patterns -> research/out/
    python3 research/pattern_lab.py --data ... --only inv_hs,double_bottom

Data: J-Quants V2 daily bars as saved by cgvhfcm445781/claude (jq_prices.py):
  data_jq/prices/prices_YYYYMM.parquet  columns date, code, Open, High, Low, Close, Volume, Value, AdjFactor
  data_jq/master.parquet                listed issues (market segment, sector)
Prices are split-adjusted here: adjusted = raw x the product of AdjFactor on every LATER date
(volume divided by the same factor).

The test (fixed before any result was seen):
  signal     known at the close of day t (only data up to t is used)
  entry      the open of day t+1
  exits      h=0: the close of day t+1 (a day trade), h=5/10/20: the close of day t+h
  cost       0.2 % a round trip, taken off every trade
  benchmark  the equal-weighted return of every stock in the universe entered at the same open
             and exited at the same close; excess = trade return - benchmark
  universe   TSE Prime / Standard / Growth domestic stocks, close >= 100 yen and a 20-day average
             trading value of at least 100 million yen (both known at t)
  stats      t = mean of the daily mean excess / its standard error over signal days
             (signals on the same day are not independent)
  split      in-sample (IS) up to 2025-12-31, out-of-sample (OOS) 2026
  adopt      long pattern: IS t >= 2.0 and OOS mean excess > 0 with OOS t >= 1.0 and >= 100 signals
             in each period, at one horizon (the table shows every horizon, so nothing is hidden)
             bearish pattern: the same with the sign flipped (a warning / exit signal: this pack is
             long only)
  keep       ('hold', 保留): passes IS but OOS is weaker, or the other way round
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

COST = 0.002
HORIZONS = (0, 5, 10, 20)
SPLIT = pd.Timestamp("2026-01-01")
MIN_VALUE = 1e8
MIN_PRICE = 100
SEGMENTS = {"0111", "0112", "0113"}   # Prime, Standard, Growth
UNIVERSE = "all"                      # or "topix500" (--universe)


# ---------------------------------------------------------------- data

def load(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "prices", "prices_*.parquet")))
    if not files:
        sys.exit("no prices_*.parquet under %s/prices" % data_dir)
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df = df.drop_duplicates(["date", "code"]).sort_values(["code", "date"])
    master = pd.read_parquet(os.path.join(data_dir, "master.parquet"))
    master = master.sort_values("Date").drop_duplicates("Code", keep="last")
    ok = master["Mkt"].isin(SEGMENTS) & (master["S17"] != "99")
    if UNIVERSE == "topix500":
        ok &= master["ScaleCat"].isin(["TOPIX Core30", "TOPIX Large70", "TOPIX Mid400"])
    keep = set(master.loc[ok, "Code"].astype(str))
    names = dict(zip(master["Code"].astype(str), master["CoName"]))
    df = df[df["code"].astype(str).isin(keep)].copy()
    # split adjustment: product of AdjFactor on later dates
    f = df["AdjFactor"].fillna(1.0)
    later = f.groupby(df["code"]).transform(lambda s: s[::-1].cumprod()[::-1].shift(-1).fillna(1.0))
    for c in ("Open", "High", "Low", "Close"):
        df[c] = df[c] * later
    df["Volume"] = df["Volume"] / later
    wide = {c: df.pivot(index="date", columns="code", values=c) for c in ("Open", "High", "Low", "Close",
                                                                          "Volume", "Value")}
    return wide, names


# ---------------------------------------------------------------- helpers

def sma(x, n):
    return x.rolling(n, min_periods=n).mean()


def rsi(c, n=14):
    d = c.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    au = up.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + au / ad)


def first(cond):
    """True on the first day of a run of True (a cross, not a state)."""
    cond = cond.fillna(False).astype(bool)
    return cond & ~cond.shift(1, fill_value=False)


def _pivots(x, k, kind):
    """Confirmed swing points of a 1-d array: (index, value, confirmed_at=index+k)."""
    n = len(x)
    out = []
    for i in range(k, n - k):
        w = x[i - k:i + k + 1]
        if np.isnan(w).any():
            continue
        if (kind == "low" and x[i] == w.min() and (w > x[i]).sum() >= 2 * k - 1) or \
           (kind == "high" and x[i] == w.max() and (w < x[i]).sum() >= 2 * k - 1):
            out.append(i)
    return out


# ---------------------------------------------------------------- chart patterns (pivot based)

def _chart_patterns(o, h, l, c, k=4):
    """Per stock: inverse head and shoulders, double bottom (bullish neckline breaks), head and
    shoulders, double top (bearish neckline breaks). Pivots are used only once confirmed (k bars later)."""
    res = {n: pd.DataFrame(False, index=c.index, columns=c.columns)
           for n in ("inv_hs", "double_bottom", "hs_top", "double_top")}
    for col in c.columns:
        hh, ll, cc = h[col].values, l[col].values, c[col].values
        n = len(cc)
        lows = _pivots(ll, k, "low")
        highs = _pivots(hh, k, "high")
        sig = {key: np.zeros(n, bool) for key in res}

        def neck_break(neck, start, bearish, key, limit=20):
            for t in range(start, min(n, start + limit)):
                if np.isnan(cc[t]) or np.isnan(cc[t - 1]):
                    continue
                if (not bearish and cc[t] > neck and cc[t - 1] <= neck) or \
                   (bearish and cc[t] < neck and cc[t - 1] >= neck):
                    sig[key][t] = True
                    return

        # bullish: inverse H&S on the last three swing lows, double bottom on the last two
        for j in range(2, len(lows)):
            a, b, d = lows[j - 2], lows[j - 1], lows[j]
            if d - a > 120 or d - a < 15:
                continue
            la, lb, ld = ll[a], ll[b], ll[d]
            sh = (la + ld) / 2
            if lb < min(la, ld) * 0.97 and abs(la - ld) / sh <= 0.05:
                neck = max(np.nanmax(hh[a:b + 1]), np.nanmax(hh[b:d + 1]))
                neck_break(neck, d + k, False, "inv_hs")
        for j in range(1, len(lows)):
            a, d = lows[j - 1], lows[j]
            if not 10 <= d - a <= 60:
                continue
            la, ld = ll[a], ll[d]
            if abs(la - ld) / ((la + ld) / 2) <= 0.03:
                mid = np.nanmax(hh[a:d + 1])
                if mid >= max(la, ld) * 1.05:
                    neck_break(mid, d + k, False, "double_bottom")
        # bearish mirrors
        for j in range(2, len(highs)):
            a, b, d = highs[j - 2], highs[j - 1], highs[j]
            if d - a > 120 or d - a < 15:
                continue
            ha, hb, hd = hh[a], hh[b], hh[d]
            sh = (ha + hd) / 2
            if hb > max(ha, hd) * 1.03 and abs(ha - hd) / sh <= 0.05:
                neck = min(np.nanmin(ll[a:b + 1]), np.nanmin(ll[b:d + 1]))
                neck_break(neck, d + k, True, "hs_top")
        for j in range(1, len(highs)):
            a, d = highs[j - 1], highs[j]
            if not 10 <= d - a <= 60:
                continue
            ha, hd = hh[a], hh[d]
            if abs(ha - hd) / ((ha + hd) / 2) <= 0.03:
                mid = np.nanmin(ll[a:d + 1])
                if mid <= min(ha, hd) * 0.95:
                    neck_break(mid, d + k, True, "double_top")
        for key in res:
            res[key][col] = sig[key]
    return res


# ---------------------------------------------------------------- every pattern

def patterns(w):
    o, h, l, c, v = w["Open"], w["High"], w["Low"], w["Close"], w["Volume"]
    body = (c - o)
    rng = (h - l).replace(0, np.nan)
    bull, bear = c > o, c < o
    ma5, ma20, ma25, ma75 = sma(c, 5), sma(c, 20), sma(c, 25), sma(c, 75)
    r = rsi(c)
    v20 = sma(v, 20).shift(1)
    low20 = l.rolling(20).min()
    down = c < ma25          # in a decline: under the 25-day average
    P = {}   # name -> (signal frame, direction +1 long / -1 bearish, Japanese label, family)

    # --- the five setups already in trader-scanner (closes only, same rules as scan.py)
    hi20 = c.shift(1).rolling(20).max()
    P["breakout_20d"] = (c > hi20, 1, "20日終値高値ブレイク（既存）", "existing")
    run = c.shift(5) / c.shift(15) - 1
    rng5 = (c.rolling(5).max() - c.rolling(5).min()) / c
    P["bull_flag"] = ((run > 0.10) & (rng5 < 0.05), 1, "ブルフラッグ（既存）", "existing")
    P["reclaim_ma20"] = ((c.shift(1) < ma20.shift(1)) & (c > ma20), 1, "20日線回復（既存）", "existing")
    P["oversold"] = (r < 30, 1, "RSI30未満（既存）", "existing")
    P["oversold_bounce"] = ((r.shift(1) < 30) & (c > c.shift(1)), 1, "RSI売られすぎからの反発（既存）", "existing")

    # --- candlesticks (sakata / Japanese classics)
    prev_o, prev_c = o.shift(1), c.shift(1)
    P["bull_engulfing"] = (bear.shift(1) & bull & (o <= prev_c) & (c >= prev_o) & down.shift(1),
                           1, "陽の包み足（下落中）", "candle")
    P["bear_engulfing"] = (bull.shift(1) & bear & (o >= prev_c) & (c <= prev_o) & ~down.shift(1).astype(bool),
                           -1, "陰の包み足（上昇中）", "candle")
    P["bull_harami"] = (bear.shift(1) & bull & (o > prev_c) & (c < prev_o) &
                        ((prev_o - prev_c) / prev_c > 0.02) & down.shift(1), 1, "陽のはらみ足（下落中）", "candle")
    soldiers = bull & bull.shift(1) & bull.shift(2) & (c > c.shift(1)) & (c.shift(1) > c.shift(2)) & \
        (body / rng > 0.5) & (body.shift(1) / rng.shift(1) > 0.5) & (body.shift(2) / rng.shift(2) > 0.5)
    P["three_white_soldiers"] = (first(soldiers) & down.shift(3), 1, "赤三兵（下落後）", "candle")
    crows = bear & bear.shift(1) & bear.shift(2) & (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & \
        (-body / rng > 0.5) & (-body.shift(1) / rng.shift(1) > 0.5) & (-body.shift(2) / rng.shift(2) > 0.5)
    P["three_black_crows"] = (first(crows) & ~down.shift(3).astype(bool), -1, "黒三兵（上昇後）", "candle")
    b1 = (o.shift(2) - c.shift(2))
    star = (b1 / c.shift(2) > 0.02) & ((c.shift(1) - o.shift(1)).abs() < 0.3 * b1) & \
        (np.maximum(o.shift(1), c.shift(1)) < c.shift(2)) & bull & (c > (o.shift(2) + c.shift(2)) / 2)
    P["morning_star"] = (star & down.shift(2), 1, "明けの明星（三川明けの明星）", "candle")
    lower = np.minimum(o, c) - l
    upper = h - np.maximum(o, c)
    P["hammer_low"] = ((lower >= 2 * body.abs()) & (upper <= body.abs()) & (l <= low20) & (body.abs() / c > 0.002),
                       1, "たくり線・下ヒゲ（20日安値）", "candle")
    gap_dn = h < l.shift(1)
    gap_up = l > h.shift(1)
    P["three_gaps_down"] = (gap_dn & gap_dn.shift(1) & gap_dn.shift(2), 1, "三空叩き込み（買い）", "candle")
    P["three_gaps_up"] = (gap_up & gap_up.shift(1) & gap_up.shift(2), -1, "三空踏み上げ（売り）", "candle")
    P["gap_up_volume"] = ((o / prev_c - 1 > 0.03) & (v > 2 * v20) & bull, 1, "窓開け上昇＋出来高（陽線）", "candle")
    P["big_bull_volume"] = ((c / o - 1 > 0.04) & (v > 3 * v20) & ((h - c) / rng < 0.2),
                            1, "出来高急増の大陽線", "candle")

    # --- chart patterns
    cp = _chart_patterns(o, h, l, c)
    P["inv_hs"] = (cp["inv_hs"], 1, "逆三尊（ネックライン突破）", "chart")
    P["double_bottom"] = (cp["double_bottom"], 1, "ダブルボトム（ネックライン突破）", "chart")
    P["hs_top"] = (cp["hs_top"], -1, "三尊（ネックライン割れ）", "chart")
    P["double_top"] = (cp["double_top"], -1, "ダブルトップ（ネックライン割れ）", "chart")
    box = (h.rolling(20).max().shift(1) / l.rolling(20).min().shift(1) - 1 < 0.08)
    P["box_breakout"] = (box & (c > h.rolling(20).max().shift(1)), 1, "保ち合い放れ（20日の値幅8%未満から上抜け）", "chart")
    P["new_high_120"] = (first(c > c.shift(1).rolling(120).max()), 1, "120日新高値（初回）", "chart")

    # --- indicators popular in Japan
    P["gc_5_25"] = (first(ma5 > ma25), 1, "ゴールデンクロス 5日/25日", "indicator")
    P["gc_25_75"] = (first(ma25 > ma75), 1, "ゴールデンクロス 25日/75日", "indicator")
    P["dc_25_75"] = (first(ma25 < ma75), -1, "デッドクロス 25日/75日", "indicator")
    dev = c / ma25 - 1
    P["dev25_m10"] = (first(dev < -0.10), 1, "25日線乖離率 -10%以下", "indicator")
    P["dev25_m20"] = (first(dev < -0.20), 1, "25日線乖離率 -20%以下", "indicator")
    P["dev25_p20"] = (first(dev > 0.20), -1, "25日線乖離率 +20%以上", "indicator")
    sd20 = c.rolling(20).std()
    P["bb_lower"] = (first(c < ma20 - 2 * sd20), 1, "ボリンジャー -2σ割れ", "indicator")
    P["bb_upper_walk"] = (first(c > ma20 + 2 * sd20), 1, "ボリンジャー +2σ超え（バンドウォーク狙い）", "indicator")
    P["rsi_20"] = (first(r < 20), 1, "RSI20未満", "indicator")
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig9 = macd.ewm(span=9, adjust=False).mean()
    P["macd_gc_below0"] = (first(macd > sig9) & (macd < 0), 1, "MACDゴールデンクロス（0より下）", "indicator")
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    cloud_top = np.maximum(span_a, span_b)
    sanyaku = (tenkan > kijun) & (c > cloud_top) & (c > c.shift(26))
    P["ichimoku_sanyaku"] = (first(sanyaku), 1, "一目均衡表 三役好転", "indicator")
    uptrend = (ma25 > ma25.shift(5)) & (c > ma75) & (c.shift(5).rolling(10).max() > ma25.shift(5) * 1.05)
    P["pullback_ma25"] = (uptrend & (l <= ma25) & (c >= ma25), 1, "押し目買い（上昇中の25日線タッチ）", "indicator")
    rng_ = np.random.default_rng(19)
    P["placebo_random"] = (pd.DataFrame(rng_.random(c.shape) < 0.01, index=c.index, columns=c.columns) & c.notna(),
                           1, "プラセボ（無作為に1%）: 評価方法の検算", "control")
    return P


# ---------------------------------------------------------------- evaluation

def forward_returns(w):
    o, c = w["Open"], w["Close"]
    entry = o.shift(-1)
    out = {}
    for hz in HORIZONS:
        exit_ = c.shift(-(hz if hz > 0 else 1))
        out[hz] = exit_ / entry - 1
    return out


def universe(w):
    c, val = w["Close"], w["Value"]
    liq = sma(val, 20)
    return (c >= MIN_PRICE) & (liq >= MIN_VALUE) & w["Open"].shift(-1).notna()


def evaluate(sig, direction, fwd, uni):
    """Per horizon and period: n signals, signal days, the mean excess over the market (gross and net
    of the 0.2 % round trip, as the mean of the daily means, so a busy day counts once), its t, the
    win rate and the raw mean return (net) of the trades. A long pattern is judged net of costs; a
    bearish pattern (a warning, no trade of its own) on the gross excess."""
    sig = sig.fillna(False).astype(bool) & uni
    rows = {}
    for hz, r in fwd.items():
        bench = r.where(uni).mean(axis=1)
        ex = r.sub(bench, axis=0).where(sig)
        raw = (r - COST).where(sig)
        for part, mask in (("IS", ex.index < SPLIT), ("OOS", ex.index >= SPLIT)):
            daily = ex[mask].mean(axis=1).dropna()
            n = int(ex[mask].notna().sum().sum())
            if len(daily) < 3 or daily.std(ddof=1) == 0:
                rows[(hz, part)] = dict(n=n, days=int(len(daily)), gross=np.nan, net=np.nan, t=np.nan,
                                        t_gross=np.nan, win=np.nan, raw=np.nan)
                continue
            se = daily.std(ddof=1) / np.sqrt(len(daily))
            gross = float(daily.mean())
            judged = gross - COST if direction > 0 else gross
            rr = raw[mask].stack().dropna()
            rows[(hz, part)] = dict(n=n, days=int(len(daily)), gross=gross, net=gross - COST,
                                    t=float(judged / se), t_gross=float(gross / se), win=float((rr > 0).mean()),
                                    raw=float(rr.mean()))
    return rows


def verdict(rows, direction):
    """(label, horizon). 採用 = adopted as a buy signal (net of costs); 警告 = adopted as a warning
    (bearish pattern, or a buy pattern whose gross excess is reliably NEGATIVE: do not buy / get out);
    保留 = one period passes, the other only points the same way; 不採用 = neither."""
    def scan(key, sign, need_n=100):
        best, label = None, None
        for hz in HORIZONS:
            a, b = rows[(hz, "IS")], rows[(hz, "OOS")]
            if a["n"] < need_n or b["n"] < need_n or np.isnan(a[key]) or np.isnan(b[key]):
                continue
            ta, tb = a[key] * sign, b[key] * sign
            if ta >= 2.0 and tb >= 1.0:
                if label != "pass" or ta + tb > best[1]:
                    best, label = (hz, ta + tb), "pass"
            elif label != "pass" and ((ta >= 2.0 and tb > 0) or (tb >= 2.0 and ta > 0)):
                if best is None or ta + tb > best[1]:
                    best, label = (hz, ta + tb), "hold"
        return label, (best[0] if best else None)

    if direction > 0:
        lab, hz = scan("t", 1)
        if lab == "pass":
            return "採用", hz
        wl, wh = scan("t_gross", -1)
        if wl == "pass":
            return "警告", wh
        if lab == "hold":
            return "保留", hz
        return "不採用", None
    lab, hz = scan("t_gross", -1)
    return {"pass": "警告", "hold": "保留"}.get(lab, "不採用"), hz


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="/home/user/cgvhfcm445781/claude/data_jq")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    ap.add_argument("--only", help="comma-separated pattern names")
    ap.add_argument("--universe", choices=("all", "topix500"), default="all")
    a = ap.parse_args(argv)
    global UNIVERSE
    UNIVERSE = a.universe
    if a.universe != "all":
        a.out = os.path.join(a.out, a.universe)
    w, names = load(a.data)
    print("data: %d days (%s to %s), %d stocks" % (len(w["Close"]), w["Close"].index[0].date(),
                                                 w["Close"].index[-1].date(), w["Close"].shape[1]), file=sys.stderr)
    fwd = forward_returns(w)
    uni = universe(w)
    P = patterns(w)
    if a.only:
        keep = set(a.only.split(","))
        P = {k: v for k, v in P.items() if k in keep}
    os.makedirs(a.out, exist_ok=True)
    table, recent = [], []
    for name, (sig, d, label, fam) in P.items():
        rows = evaluate(sig, d, fwd, uni)
        v, hz = verdict(rows, d)
        rec = {"pattern": name, "label": label, "family": fam, "direction": d, "verdict": v, "best_h": hz}
        for (h_, part), x in rows.items():
            for k, val in x.items():
                rec["%s_h%d_%s" % (part, h_, k)] = val
        table.append(rec)
        print("%-22s %-4s best h=%-4s" % (name, v, hz) + "  ".join(
            " h%d IS %+.2f%%(t%+.1f) OOS %+.2f%%(t%+.1f)" % (h_, 100 * rows[(h_, "IS")]["gross"],
                                                        rows[(h_, "IS")]["t"], 100 * rows[(h_, "OOS")]["gross"],
                                                        rows[(h_, "OOS")]["t"]) for h_ in (0, 5, 20)),
            file=sys.stderr)
        last = sig.fillna(False).astype(bool) & uni.reindex_like(sig).fillna(False)
        for code in last.columns[last.iloc[-1].values]:
            recent.append({"date": str(last.index[-1].date()), "pattern": name, "code": code[:4],
                           "name": names.get(code, "")})
    df = pd.DataFrame(table)
    df.to_csv(os.path.join(a.out, "pattern_results.csv"), index=False)
    with open(os.path.join(a.out, "latest_signals.json"), "w", encoding="utf-8") as fh:
        json.dump(recent, fh, ensure_ascii=False, indent=1)
    print(df[["pattern", "verdict", "best_h"]].to_string(index=False))


if __name__ == "__main__":
    main()
