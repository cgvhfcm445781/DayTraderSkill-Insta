#!/usr/bin/env python3
"""Does the Time Machine's forecast come true? A walk-forward test on TSE stocks.

    TRADER_MARKET=jp python3 research/timemachine_test.py --codes codes.txt --cache DIR

For every stock and every session with at least 20 full sessions before it, take the skill pack's
default plan: the 15-minute opening-range breakout (entry at the close of the first bar that closes
above the range high), stop at the range midpoint, target 2R, out at the close. Run the Time Machine
exactly as trader-timemachine does (its own simulate() and history_replay(), the same pool of past
5-minute bars, seed 19), using only the sessions BEFORE that day, then look at what the day really did.

Questions:
  calibration  when it says "target first 40 %", does the target come first 40 % of the time?
  selection    do the trades it rates best (high p_target, positive simulated R, "leans toward the
               target") do better than the rest?
Cost: 0.1 % of the price each way, expressed in R.
"""

import argparse
import datetime as dt
import gzip
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TM_PATH = os.path.join(HERE, "..", ".claude", "skills", "trader-timemachine", "timemachine.py")


def load_tm():
    os.environ["TRADER_MARKET"] = "jp"
    spec = importlib.util.spec_from_file_location("timemachine", TM_PATH)
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    return tm


def get_chart(tm, code, cache, pause):
    p = os.path.join(cache, "%s.json.gz" % code)
    if os.path.exists(p):
        return gzip.open(p, "rt").read()
    text = tm.fetch_chart(code)
    with gzip.open(p, "wt") as fh:
        fh.write(text)
    time.sleep(pause)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--replays", type=int, default=2000)
    ap.add_argument("--min-pool", type=int, default=20)
    ap.add_argument("--pause", type=float, default=0.4)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(argv)
    tm = load_tm()
    os.makedirs(a.cache, exist_ok=True)
    codes = [c.strip() for c in open(a.codes) if c.strip()]
    now = dt.datetime.utcnow()
    rule = {"or_minutes": 15, "stop_rule": "or_mid", "target_r": 2.0}
    n_or = 3
    last = tm.SESSION_BARS - 1
    rows = []
    for ci, code in enumerate(codes):
        try:
            text = get_chart(tm, code, a.cache, a.pause)
            result = tm.chart_result(text, code)
        except Exception as e:                           # noqa: BLE001
            print("  %s: %s" % (code, e), file=sys.stderr)
            continue
        _, bars, _ = tm.parse_bars(result, now)
        days = tm.split_sessions(bars)
        full, _ = tm.full_sessions(days, "9999-12-31")
        for i in range(a.min_pool, len(full)):
            d, D = full[i]
            prior = full[max(0, i - 60):i]
            oh, ol = tm.opening_range(D, n_or)
            k = next((j for j in range(n_or, last) if D[j]["c"] > oh), None)
            if k is None:
                continue
            e = round(D[k]["c"], 2)
            s = tm.rule_stop(rule, oh, ol, e, True)
            risk = e - s
            if risk <= 0 or risk / e < 0.001:
                continue                                  # a stop inside the spread: the skill refuses those
            t = round(e + 2 * risk, 2)
            mc = tm.simulate(tm.build_pool(prior), e, s, t, k, last, replays=a.replays, seed=19)
            hist = tm.history_replay(prior, rule, last)
            oc = None
            for b in D[k + 1:last + 1]:
                if b["l"] <= s:
                    oc = "stop"
                    break
                if b["h"] >= t:
                    oc = "target"
                    break
            R = 2.0 if oc == "target" else -1.0 if oc == "stop" else (D[last]["c"] - e) / risk
            rows.append(dict(code=code, date=d, bar=k, entry=e, risk_pct=risk / e, p_target=mc["p_target"],
                             p_stop=mc["p_stop"], p_neither=mc["p_neither"], sim_R=mc["avg_R"],
                             verdict=tm.verdict(mc).split(":")[0], hist_n=hist["triggered"], hist_R=hist["avg_R"],
                             outcome=oc or "close", R=R, R_net=R - 0.002 * e / risk))
        if ci % 25 == 0:
            print("  %d / %d stocks, %d trades" % (ci, len(codes), len(rows)), file=sys.stderr)
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "timemachine_trades.csv"), index=False)
    report(df)


def report(df):
    print("trades %d, stocks %d, sessions %s..%s" % (len(df), df.code.nunique(), df.date.min(), df.date.max()))
    print("all trades: target first %.1f%%, stop first %.1f%%, neither %.1f%%; avg R %+.3f, net of cost %+.3f" % (
        100 * (df.outcome == "target").mean(), 100 * (df.outcome == "stop").mean(),
        100 * (df.outcome == "close").mean(), df.R.mean(), df.R_net.mean()))
    print("forecast on average: target %.1f%%, stop %.1f%%, sim R %+.3f" % (
        100 * df.p_target.mean(), 100 * df.p_stop.mean(), df.sim_R.mean()))
    print("\ncalibration (p_target quintiles):")
    df["q"] = pd.qcut(df.p_target, 5, labels=False, duplicates="drop")
    g = df.groupby("q").agg(n=("R", "size"), forecast=("p_target", "mean"),
                            actual=("outcome", lambda x: (x == "target").mean()),
                            f_stop=("p_stop", "mean"), a_stop=("outcome", lambda x: (x == "stop").mean()),
                            R=("R", "mean"), R_net=("R_net", "mean"))
    print(g.round(3).to_string())
    print("\nby simulated R quintile:")
    df["qr"] = pd.qcut(df.sim_R, 5, labels=False, duplicates="drop")
    print(df.groupby("qr").agg(n=("R", "size"), sim_R=("sim_R", "mean"), R=("R", "mean"),
                               R_net=("R_net", "mean")).round(3).to_string())
    print("\nby verdict:")
    print(df.groupby("verdict").agg(n=("R", "size"), p_target=("p_target", "mean"), R=("R", "mean"),
                                    R_net=("R_net", "mean")).round(3).to_string())
    print("\nby the history replay's own average R (the 'every past time' half):")
    df["qh"] = pd.qcut(df.hist_R, 5, labels=False, duplicates="drop")
    print(df.groupby("qh").agg(n=("R", "size"), hist_R=("hist_R", "mean"), R=("R", "mean"),
                               R_net=("R_net", "mean")).round(3).to_string())
    for col in ("p_target", "sim_R", "hist_R"):
        x = df[[col, "R"]].dropna()
        print("rank corr %s vs actual R: %+.3f (n %d)" % (col, x[col].rank().corr(x.R.rank()), len(x)))


if __name__ == "__main__":
    main()
