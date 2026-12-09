#!/usr/bin/env python3
"""The Time Machine's idea on daily bars, for swing trades, walk-forward over 5 years of J-Quants data.

    python3 research/timemachine_swing.py --data /home/user/jq_data

Plan for each stock on every 10th session (2022-06 ..): buy the next open, stop 2 ATR(14) under it,
target 4 ATR over it (2R), at most 20 sessions, else out at the 20th close.
Forecast like trader-timemachine: 2,000 replays of the next 20 days, each day drawn at random from the
stock's own last 120 daily bars (open/high/low/close as ratios to the previous close), stop checked before
the target inside a bar. -> forecast p(target first), p(stop first), average R.
Then the real outcome over the next 20 sessions. Calibration and selection by quintile of the forecast.
Cost 0.2 % round trip, in R.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_lab as lab  # noqa: E402

LOOK = 120
HZ = 20
REPLAYS = 2000
STEP = 10


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/jq_data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    a = ap.parse_args(argv)
    w, _ = lab.load(a.data)
    uni = lab.universe(w).values
    O, H, L, C = (w[k].values for k in ("Open", "High", "Low", "Close"))
    idx = w["Close"].index
    pc = np.vstack([np.full(C.shape[1], np.nan), C[:-1]])
    ro, rh, rl, rc = O / pc, H / pc, L / pc, C / pc
    tr = np.fmax(H - L, np.fmax(abs(H - pc), abs(L - pc)))
    atr = pd.DataFrame(tr).rolling(14).mean().values
    rng = np.random.default_rng(19)
    rows = []
    days = [t for t in range(LOOK + 1, len(idx) - HZ - 1, STEP) if idx[t] >= pd.Timestamp("2022-06-01")]
    for n, t in enumerate(days):
        for j in np.where(uni[t])[0]:
            e = O[t + 1, j]
            if np.isnan(e) or np.isnan(atr[t, j]) or atr[t, j] <= 0:
                continue
            past = slice(t - LOOK + 1, t + 1)
            P = np.stack([ro[past, j], rh[past, j], rl[past, j], rc[past, j]], 1)
            P = P[~np.isnan(P).any(1)]
            if len(P) < LOOK * 0.9:
                continue
            risk = 2 * atr[t, j]
            s, g = e - risk, e + 2 * risk
            # replays: day 1 starts at the entry (the open), so only its high/low/close relative to the open count
            draw = P[rng.integers(0, len(P), size=(REPLAYS, HZ))]
            prev0 = e / draw[:, 0, 0]                     # so that day 1 opens at the entry
            close_path = prev0[:, None] * np.cumprod(draw[:, :, 3], axis=1)
            prev = np.concatenate([prev0[:, None], close_path[:, :-1]], 1)
            hi, lo = prev * draw[:, :, 1], prev * draw[:, :, 2]
            hit_s = lo <= s
            hit_g = (hi >= g) & ~hit_s
            fs = np.where(hit_s.any(1), hit_s.argmax(1), HZ)
            fg = np.where(hit_g.any(1), hit_g.argmax(1), HZ)
            tgt = fg < fs
            stp = (fs <= fg) & (fs < HZ)
            Rsim = np.where(tgt, 2.0, np.where(stp, -1.0, (close_path[:, -1] - e) / risk))
            # the real path
            hh, ll, cc = H[t + 1:t + 1 + HZ, j], L[t + 1:t + 1 + HZ, j], C[t + 1:t + 1 + HZ, j]
            if np.isnan(cc).any():
                continue
            rs, rg = ll <= s, (hh >= g) & ~(ll <= s)
            a_s = rs.argmax() if rs.any() else HZ
            a_g = rg.argmax() if rg.any() else HZ
            oc = "target" if a_g < a_s else "stop" if a_s < HZ else "close"
            R = 2.0 if oc == "target" else -1.0 if oc == "stop" else (cc[-1] - e) / risk
            rows.append((idx[t], j, tgt.mean(), stp.mean(), Rsim.mean(), oc, R, R - 0.002 * e / risk,
                         P[:, 3].prod() ** (1 / len(P)) - 1))
        if n % 10 == 0:
            print("  %d / %d dates, %d trades" % (n, len(days), len(rows)), file=sys.stderr)
    df = pd.DataFrame(rows, columns=["date", "j", "p_target", "p_stop", "sim_R", "outcome", "R", "R_net",
                                     "drift"])
    os.makedirs(a.out, exist_ok=True)
    df.drop(columns=["j"]).to_csv(os.path.join(a.out, "timemachine_swing_summary_input.csv.gz"), index=False)
    print("trades %d  actual: target %.1f%% stop %.1f%% neither %.1f%%  R %+.3f net %+.3f" % (
        len(df), 100 * (df.outcome == "target").mean(), 100 * (df.outcome == "stop").mean(),
        100 * (df.outcome == "close").mean(), df.R.mean(), df.R_net.mean()))
    print("forecast: target %.1f%% stop %.1f%% sim R %+.3f" % (100 * df.p_target.mean(), 100 * df.p_stop.mean(),
                                                            df.sim_R.mean()))
    df["q"] = pd.qcut(df.sim_R, 5, labels=False)
    df["period"] = np.where(df.date < pd.Timestamp("2024-04-01"), "IS", "OOS")
    g = df.groupby(["period", "q"]).agg(n=("R", "size"), sim_R=("sim_R", "mean"), f_target=("p_target", "mean"),
                                        a_target=("outcome", lambda x: (x == "target").mean()),
                                        f_stop=("p_stop", "mean"), a_stop=("outcome", lambda x: (x == "stop").mean()),
                                        R=("R", "mean"), R_net=("R_net", "mean"))
    print(g.round(3).to_string())
    print("rank corr sim_R vs actual R: %+.3f; drift vs sim_R: %+.3f" % (
        df.sim_R.rank().corr(df.R.rank()), df.drift.rank().corr(df.sim_R.rank())))


if __name__ == "__main__":
    main()
