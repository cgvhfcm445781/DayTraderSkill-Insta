#!/usr/bin/env python3
"""Download J-Quants V2 daily bars (all stocks, one request per date) and listings into a folder that
research/pattern_lab.py and research/discover.py read.

    python3 research/fetch_jquants.py --out /home/user/jq_data --from 2021-12-09

The API key is read from JQUANTS_API_KEY. In a Claude cloud session the key is saved as a network secret
and the proxy fills in the x-api-key header, so the variable can stay unset ("proxy-injected" is sent and
replaced). Keep the downloaded data out of public repositories: J-Quants does not allow redistribution.

Output:
  prices/prices_YYYYMM.parquet   date code Open High Low Close Volume Value AdjFactor (raw prices)
  master.parquet                 one row per code: its latest listing seen, so delisted stocks keep
                                 their last segment (old segments mapped: 1st -> Prime, 2nd and JASDAQ
                                 Standard -> Standard, Mothers and JASDAQ Growth -> Growth)
  done.json                      dates already fetched (re-running continues where it stopped)
"""

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

BASE = "https://api.jquants.com/v2"
OLD_MKT = {"0101": "0111", "0102": "0112", "0106": "0112", "0104": "0113", "0107": "0113"}
COLS = {"Date": "date", "Code": "code", "O": "Open", "H": "High", "L": "Low", "C": "Close",
        "Vo": "Volume", "Va": "Value", "AdjFactor": "AdjFactor"}


def get(path, **params):
    key = os.environ.get("JQUANTS_API_KEY") or "proxy-injected"
    rows, pkey = [], None
    while True:
        q = dict(params)
        if pkey:
            q["pagination_key"] = pkey
        url = "%s%s?%s" % (BASE, path, urllib.parse.urlencode(q))
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"x-api-key": key})
                with urllib.request.urlopen(req, timeout=60) as r:
                    doc = json.load(r)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise SystemExit("%s -> HTTP %d %s" % (url, e.code, e.read()[:300]))
            except (urllib.error.URLError, TimeoutError):
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit("gave up on %s" % url)
        rows += doc.get("data", [])
        pkey = doc.get("pagination_key")
        if not pkey:
            return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="start", default="2021-12-09")
    ap.add_argument("--to", dest="end", default=dt.date.today().isoformat())
    ap.add_argument("--pause", type=float, default=0.5)
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "prices"), exist_ok=True)
    done_path = os.path.join(a.out, "done.json")
    done = set(json.load(open(done_path))) if os.path.exists(done_path) else set()
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)

    # listings: the first business day of each quarter, plus the end
    mrows = []
    d = start
    while d <= end:
        mrows += get("/equities/master", date=d.strftime("%Y%m%d"))
        d = (pd.Timestamp(d) + pd.offsets.QuarterBegin(startingMonth=1)).date()
        time.sleep(a.pause)
    mrows += get("/equities/master")
    m = pd.DataFrame(mrows)
    m["Mkt"] = m["Mkt"].map(lambda x: OLD_MKT.get(x, x))
    m = m.sort_values("Date").drop_duplicates("Code", keep="last")
    m["Date"] = pd.to_datetime(m["Date"])
    m.to_parquet(os.path.join(a.out, "master.parquet"), index=False)
    print("master: %d codes" % len(m), file=sys.stderr)

    # prices, month by month
    month, buf = None, []

    def flush():
        if not buf:
            return
        df = pd.DataFrame(buf).rename(columns=COLS)[list(COLS.values())]
        df["date"] = pd.to_datetime(df["date"])
        p = os.path.join(a.out, "prices", "prices_%s.parquet" % month)
        if os.path.exists(p):
            df = pd.concat([pd.read_parquet(p), df]).drop_duplicates(["date", "code"], keep="last")
        df.to_parquet(p, index=False)
        json.dump(sorted(done), open(done_path, "w"))
        buf.clear()

    d = start
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in done:
            if month and d.strftime("%Y%m") != month:
                flush()
            month = d.strftime("%Y%m")
            rows = get("/equities/bars/daily", date=d.strftime("%Y%m%d"))
            buf += rows
            done.add(d.isoformat())
            print("%s %d" % (d, len(rows)), file=sys.stderr)
            time.sleep(a.pause)
        d += dt.timedelta(days=1)
    flush()


if __name__ == "__main__":
    main()
