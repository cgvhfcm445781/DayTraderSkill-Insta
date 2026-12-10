#!/usr/bin/env python3
"""10 years of daily bars from Yahoo Finance (yfinance) for every stock listed now on the TSE Prime,
Standard and Growth markets (the list comes from the J-Quants master file).

    python3 research/fetch_yahoo.py --master /home/user/jq_data/master.parquet --out /home/user/yf_data

Writes yf_YYYY.parquet files: date, code, Open, High, Low, Close (split-adjusted), AdjClose (also
dividend-adjusted: total return), Volume (split-adjusted), Dividends, Splits.
Yahoo only has stocks that are still listed: stocks delisted before today are missing (survivorship).
"""

import argparse
import os
import sys
import time

import pandas as pd
import yfinance as yf


def download(codes, period="10y", batch=100, log=sys.stderr):
    """Daily bars for 4-character TSE codes; returns one long table (code in J-Quants' 5-character form)."""
    parts = []
    for i in range(0, len(codes), batch):
        chunk = codes[i:i + batch]
        tick = [c + ".T" for c in chunk]
        for attempt in range(3):
            try:
                df = yf.download(tick, period=period, auto_adjust=False, actions=True, group_by="ticker",
                                 threads=True, progress=False)
                break
            except Exception as e:                            # noqa: BLE001
                print("  retry %s: %s" % (chunk[0], e), file=log)
                time.sleep(10)
        else:
            continue
        for t, c in zip(tick, chunk):
            if t not in df.columns.get_level_values(0):
                continue
            x = df[t].dropna(subset=["Close"])
            if x.empty:
                continue
            x = x.rename(columns={"Adj Close": "AdjClose", "Stock Splits": "Splits"}).reset_index()
            x["date"] = pd.to_datetime(x["Date"]).dt.tz_localize(None).dt.normalize()
            x["code"] = c + "0"                               # J-Quants 5-digit code
            parts.append(x[["date", "code", "Open", "High", "Low", "Close", "AdjClose", "Volume", "Dividends",
                            "Splits"]])
        print("  %d / %d" % (min(i + batch, len(codes)), len(codes)), file=log)
        time.sleep(1)
    return pd.concat(parts, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="/home/user/jq_data/master.parquet")
    ap.add_argument("--out", default="/home/user/yf_data")
    ap.add_argument("--period", default="10y")
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args(argv)
    m = pd.read_parquet(a.master).sort_values("Date").drop_duplicates("Code", keep="last")
    m = m[m["Mkt"].isin(["0111", "0112", "0113"]) & (m["S17"] != "99")]
    m = m[m["Date"] == m["Date"].max()]                      # listed on the latest master date
    codes = sorted(c[:4] for c in m["Code"].astype(str))
    os.makedirs(a.out, exist_ok=True)
    allx = download(codes, a.period, a.batch)
    for y, g in allx.groupby(allx.date.dt.year):
        g.to_parquet(os.path.join(a.out, "yf_%d.parquet" % y), index=False)
    print("%d stocks, %d rows, %s .. %s" % (allx.code.nunique(), len(allx), allx.date.min().date(),
                                           allx.date.max().date()))


if __name__ == "__main__":
    main()
