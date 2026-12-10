#!/usr/bin/env python3
"""Market profiles for the day-trader skills. Standard library only.

Two markets:
  us  NYSE / Nasdaq, New York time (the default, unchanged behaviour)
  jp  Tokyo Stock Exchange (TSE), Japan time (JST, UTC+9, no daylight time)

Pick the market with, in order:
  1. the environment variable TRADER_MARKET=jp
  2. "market": "jp" in trader/config.json (the folder the tools run from)
Anything else is us.

Each tool calls apply(globals()) once at import. For us it does nothing. For
jp it swaps the tool's clock (New York -> Tokyo), the holiday list (NYSE ->
TSE), the session times, the default entry window and flat-by time, the
Yahoo symbol (7203 -> 7203.T) and the printed words ($ -> yen, ET -> JST).

The TSE session (since 2024-11-05):
  morning    9:00 to 11:30
  lunch      11:30 to 12:30, no trading
  afternoon  12:30 to 15:30 (continuous trading to 15:25, then the closing auction)
No half days. Closed on weekends, Japanese national holidays and Dec 31 to Jan 3.

Yahoo's free TSE intraday bars (checked 2026-12): the 9:00 opening auction
and the 15:30 closing auction are often missing from the 1- and 5-minute
bars, and the first bar of the day is often 9:05. The tools that need a full
session (the scanner's opening range, the Time Machine) allow for that.

Shares trade in lots of 100 (tangen). Prices are yen.
"""

import datetime
import json
import os
import re

US, JP = "us", "jp"

TSE_HOLIDAYS = {
    # 2026: checked against the days 7203.T did not trade (Yahoo daily bars, Jan to Dec 8 2026)
    "2026-01-01": "New Year holiday (Ganjitsu)",
    "2026-01-02": "New Year holiday",
    "2026-01-12": "Coming of Age Day",
    "2026-02-11": "National Foundation Day",
    "2026-02-23": "Emperor's Birthday",
    "2026-03-20": "Vernal Equinox Day",
    "2026-04-29": "Showa Day",
    "2026-05-04": "Greenery Day",
    "2026-05-05": "Children's Day",
    "2026-05-06": "Substitute holiday (Constitution Day)",
    "2026-07-20": "Marine Day",
    "2026-08-11": "Mountain Day",
    "2026-09-21": "Respect for the Aged Day",
    "2026-09-22": "National holiday (between two holidays)",
    "2026-09-23": "Autumnal Equinox Day",
    "2026-10-12": "Sports Day",
    "2026-11-03": "Culture Day",
    "2026-11-23": "Labor Thanksgiving Day",
    "2026-12-31": "Year-end holiday",
    # 2027: the national holiday law; equinox days from the official almanac
    "2027-01-01": "New Year holiday (Ganjitsu)",
    "2027-01-11": "Coming of Age Day",
    "2027-02-11": "National Foundation Day",
    "2027-02-23": "Emperor's Birthday",
    "2027-03-22": "Substitute holiday (Vernal Equinox Day)",
    "2027-04-29": "Showa Day",
    "2027-05-03": "Constitution Day",
    "2027-05-04": "Greenery Day",
    "2027-05-05": "Children's Day",
    "2027-07-19": "Marine Day",
    "2027-08-11": "Mountain Day",
    "2027-09-20": "Respect for the Aged Day",
    "2027-09-23": "Autumnal Equinox Day",
    "2027-10-11": "Sports Day",
    "2027-11-03": "Culture Day",
    "2027-11-23": "Labor Thanksgiving Day",
    "2027-12-31": "Year-end holiday",
}

JP_OPEN = datetime.time(9, 0)
JP_LUNCH = (datetime.time(11, 30), datetime.time(12, 30))
JP_CLOSE = datetime.time(15, 30)
JP_LAST_BAR_END = datetime.time(15, 25)   # continuous trading ends; 15:25-15:30 is the closing auction
JP_OFFSET = 9
LOT = 100

# Times and money a JP session needs instead of the New York ones.
JP_TIME_DEFAULTS = {"no_entries_before": "09:15", "no_entries_after": "15:00", "flat_by": "15:20"}
JP_MONEY_DEFAULTS = {"max_order_usd": 1000000, "min_order_usd": 1000, "max_loss_per_trade_usd": 10000,
                     "max_daily_loss_usd": 30000}

_CODE = re.compile(r"^\d{3}[0-9A-Z]$")   # 7203, 130A (letters in codes since 2024)


def detect(config="trader/config.json"):
    """'jp' or 'us'."""
    env = (os.environ.get("TRADER_MARKET") or "").strip().lower()
    if env in (US, JP):
        return env
    try:
        with open(config, encoding="utf-8") as fh:
            doc = json.load(fh)
        m = str((doc or {}).get("market") or "").strip().lower()
        return JP if m in (JP, "jpx", "tse", "japan") else US
    except (OSError, ValueError, AttributeError):
        return US


MARKET = detect()


def is_jp():
    return MARKET == JP


# ---------------------------------------------------------------- symbols

def jp_code(sym):
    """'7203', '7203.T', '7203.t', ' 130a ' -> '7203' / '130A'. Anything else unchanged (upper)."""
    s = str(sym or "").strip().upper()
    if s.endswith(".T") and _CODE.match(s[:-2]):
        return s[:-2]
    return s


def jp_yahoo(sym):
    """Our code -> Yahoo's symbol: 7203 -> 7203.T. A symbol already carrying a suffix is kept."""
    s = jp_code(sym)
    if _CODE.match(s):
        return s + ".T"
    return s.replace(".", "-")


def is_jp_code(sym):
    return bool(_CODE.match(jp_code(sym)))


# ---------------------------------------------------------------- tick sizes (yobine)

# (price up to and including, tick). TOPIX 500 stocks trade on the finer table.
TICKS_TOPIX500 = [(1000, 0.1), (3000, 0.5), (10000, 1), (30000, 5), (100000, 10), (300000, 50),
                  (1000000, 100), (3000000, 500), (10000000, 1000), (30000000, 5000), (None, 10000)]
TICKS_STANDARD = [(3000, 1), (5000, 5), (30000, 10), (50000, 50), (300000, 100), (500000, 500),
                  (3000000, 1000), (5000000, 5000), (30000000, 10000), (50000000, 50000), (None, 100000)]


def tick_size(price, topix500=False):
    """The TSE price step at this price. Without topix500 the standard (coarser) table is used:
    a price on it is valid for every stock, TOPIX 500 or not."""
    for top, tick in (TICKS_TOPIX500 if topix500 else TICKS_STANDARD):
        if top is None or price <= top:
            return tick
    return 1


def _to_tick(price, tick, how):
    from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_UP
    p, t = Decimal(str(price)), Decimal(str(tick))
    mode = {"down": ROUND_FLOOR, "up": ROUND_CEILING, "nearest": ROUND_HALF_UP}[how]
    return float((p / t).quantize(Decimal(1), rounding=mode) * t)


def floor_tick(price, topix500=False):
    """A long's stop: down to the tick (away from the entry)."""
    return _to_tick(price, tick_size(price, topix500), "down")


def round_tick(price, topix500=False):
    return _to_tick(price, tick_size(price, topix500), "nearest")


def topix500_codes(path="trader/universe.txt"):
    """Codes the universe file marks as TOPIX Core30 / Large70 / Mid400 (empty if there is no file)."""
    out = set()
    try:
        with open(path, encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.rstrip("\n").split("|")
                if len(parts) > 3 and parts[3].startswith(("TOPIX Core30", "TOPIX Large70", "TOPIX Mid400")):
                    out.add(parts[0].strip().upper())
    except OSError:
        pass
    return out


# ---------------------------------------------------------------- the TSE clock

def jst_offset(utc=None):
    return JP_OFFSET


def jst_to_utc(local):
    return local - datetime.timedelta(hours=JP_OFFSET)


def in_session(t):
    """True when a TSE wall-clock time is inside trading hours (not the lunch break)."""
    return JP_OPEN <= t < JP_LUNCH[0] or JP_LUNCH[1] <= t < JP_CLOSE


def in_lunch(t):
    return JP_LUNCH[0] <= t < JP_LUNCH[1]


def grid_minutes(step=5):
    """Minutes after midnight of every bar START in a TSE session: 9:00..11:25 and 12:30..15:20
    for 5-minute bars (65 bars). The 11:30 morning-close print and the closing auction are left out."""
    out = []
    for a, b in ((JP_OPEN, JP_LUNCH[0]), (JP_LUNCH[1], JP_LAST_BAR_END)):
        m, end = a.hour * 60 + a.minute, b.hour * 60 + b.minute
        while m + step <= end:
            out.append(m)
            m += step
    return out


def us_grid_minutes(step=5):
    return list(range(9 * 60 + 30, 16 * 60, step))


# ---------------------------------------------------------------- words

_WORDS = [
    (re.compile(r"\$"), lambda m: "¥"),
    (re.compile(r"\bNew York time\b"), lambda m: "Tokyo time"),
    (re.compile(r"\bNew York\b"), lambda m: "Tokyo"),
    (re.compile(r"\bNYSE\b"), lambda m: "TSE"),
    (re.compile(r"nyse\.com"), lambda m: "jpx.co.jp"),
    (re.compile(r"\bET\b"), lambda m: "JST"),
    (re.compile(r"\bUS-listed\b"), lambda m: "TSE-listed"),
]


def localize(text):
    """Printed words for a JP session: $ -> yen, ET -> JST, New York -> Tokyo, NYSE -> TSE."""
    for rx, fn in _WORDS:
        text = rx.sub(fn, text)
    return text


def _make_print(builtin_print):
    def jp_print(*args, **kw):
        builtin_print(*[localize(a) if isinstance(a, str) else a for a in args], **kw)
    return jp_print


# ---------------------------------------------------------------- apply

def apply(g):
    """Switch one tool's module globals to the TSE when the market is jp. Returns the market."""
    if MARKET != JP:
        return MARKET
    if "eastern_offset" in g:
        g["eastern_offset"] = jst_offset
    if "eastern_to_utc" in g:
        g["eastern_to_utc"] = jst_to_utc
    for name in ("NYSE_HOLIDAYS",):
        if isinstance(g.get(name), dict):
            g[name].clear()
            g[name].update(TSE_HOLIDAYS)
    if isinstance(g.get("NYSE_EARLY_CLOSE"), dict):
        g["NYSE_EARLY_CLOSE"].clear()
    if "CALENDAR_YEARS" in g:
        g["CALENDAR_YEARS"] = (2026, 2027)
    if "OPEN" in g:
        g["OPEN"] = JP_OPEN
    if "CLOSE" in g:
        g["CLOSE"] = JP_CLOSE
    if "EARLY" in g:
        g["EARLY"] = JP_CLOSE
    if isinstance(g.get("DEFAULTS"), dict):
        d = g["DEFAULTS"]
        for k, v in JP_TIME_DEFAULTS.items():
            if k in d:
                d[k] = v
        for k, v in JP_MONEY_DEFAULTS.items():
            if k in d:
                d[k] = v
    for name in ("to_yahoo", "yahoo_symbol"):
        if name in g:
            g[name] = jp_yahoo
    import builtins
    g["print"] = _make_print(builtins.print)
    g["MARKET"] = JP
    return JP
