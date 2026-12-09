"""The Tokyo Stock Exchange mode ("market": "jp"), on real data saved 2026-12-08/09:
JPX's listed-company list of 2026-11-30, Yahoo 5-minute bars of 9984 / 7203 / 6758 for the
5 sessions to Dec 8 2026, and 60 days of 9984 5-minute bars.

Each tool runs in a subprocess with TRADER_MARKET=jp, the way a person runs it."""

import datetime
import json
import os
import subprocess
import sys
import tempfile
import unittest

from _load import ROOT, FIX

sys.path.insert(0, os.path.join(ROOT, "trader-market"))
import market  # noqa: E402

JP = os.path.join(FIX, "jp")
CHARTS = os.path.join(JP, "charts5d")
SIXTY = os.path.join(JP, "9984-60d5m.json.gz")


def tool(folder, name):
    return os.path.join(ROOT, folder, name + ".py")


class Run(object):
    """A scratch project folder; run(...) -> (code, stdout, stderr)."""

    def __init__(self, config=None):
        self.dir = tempfile.mkdtemp(prefix="jp-")
        os.makedirs(os.path.join(self.dir, "trader"))
        if config is not None:
            with open(os.path.join(self.dir, "trader", "config.json"), "w") as fh:
                json.dump(config, fh)

    def run(self, script, *args, env_market="jp"):
        env = dict(os.environ)
        env.pop("TRADER_MARKET", None)
        if env_market:
            env["TRADER_MARKET"] = env_market
        p = subprocess.run([sys.executable, script] + list(args), cwd=self.dir, env=env,
                           capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout, p.stderr

    def read(self, rel):
        with open(os.path.join(self.dir, rel), encoding="utf-8") as fh:
            return json.load(fh)


class Market(unittest.TestCase):
    def test_tse_holidays_2026_match_the_days_7203_did_not_trade(self):
        # weekdays without a Yahoo daily bar for 7203.T, Jan 1 to Dec 8 2026
        seen = ["2026-01-01", "2026-01-02", "2026-01-12", "2026-02-11", "2026-02-23", "2026-03-20",
                "2026-04-29", "2026-05-04", "2026-05-05", "2026-05-06", "2026-07-20", "2026-08-11",
                "2026-09-21", "2026-09-22", "2026-09-23", "2026-10-12", "2026-11-03", "2026-11-23"]
        listed = sorted(d for d in market.TSE_HOLIDAYS if "2026-01-01" <= d <= "2026-12-08")
        self.assertEqual(listed, seen)

    def test_every_holiday_is_a_weekday(self):
        for d in market.TSE_HOLIDAYS:
            self.assertLess(datetime.date.fromisoformat(d).weekday(), 5, d)

    def test_grid_skips_lunch_and_the_closing_auction(self):
        g = market.grid_minutes(5)
        self.assertEqual(len(g), 65)
        self.assertEqual((g[0], g[29], g[30], g[-1]), (9 * 60, 11 * 60 + 25, 12 * 60 + 30, 15 * 60 + 20))
        self.assertTrue(market.in_lunch(datetime.time(11, 30)))
        self.assertFalse(market.in_session(datetime.time(12, 0)))
        self.assertTrue(market.in_session(datetime.time(12, 30)))

    def test_symbols(self):
        self.assertEqual(market.jp_yahoo("7203"), "7203.T")
        self.assertEqual(market.jp_yahoo("130a.t"), "130A.T")
        self.assertEqual(market.jp_code("9984.T"), "9984")
        self.assertTrue(market.is_jp_code("130A"))
        self.assertFalse(market.is_jp_code("TSLA"))

    def test_tick_sizes(self):
        self.assertEqual(market.floor_tick(3077.5), 3075.0)          # standard table: 5 yen over 3,000
        self.assertEqual(market.floor_tick(3077.5, True), 3077.0)    # TOPIX 500: 1 yen
        self.assertEqual(market.floor_tick(851.37, True), 851.3)     # TOPIX 500: 0.1 yen under 1,000
        self.assertEqual(market.round_tick(2999.6), 3000.0)

    def test_words(self):
        self.assertEqual(market.localize("$3,077.00 at 10:15 ET, New York, NYSE"),
                         "¥3,077.00 at 10:15 JST, Tokyo, TSE")

    def test_us_is_the_default(self):
        r = Run()
        code, out, _ = r.run(tool("trader-alerts", "alerts"), "clock", "--now", "2026-12-08 11:50",
                             env_market=None)
        self.assertIn("New York", out)


class Flow(unittest.TestCase):
    """scanner -> entry -> exit -> time machine -> budget -> risk on SoftBank Group (9984), Dec 8 2026."""

    @classmethod
    def setUpClass(cls):
        cls.r = Run({"market": "jp", "budget": 1000000, "max_loss_per_trade_usd": 15000})

    def test_1_universe_from_jpx(self):
        code, out, _ = self.r.run(tool("trader-scanner", "scan"), "universe", "--offline", JP, "--json")
        doc = json.loads(out)
        self.assertEqual((code, doc["rows"], doc["count"], doc["as_of"]), (0, 4450, 3689, "2026-11-30"))
        code, out, _ = self.r.run(tool("trader-scanner", "scan"), "universe", "--offline", JP, "--topix500",
                                  "--out", "trader/topix500.txt", "--json")
        self.assertEqual(json.loads(out)["count"], 501)
        with open(os.path.join(self.r.dir, "trader", "universe.txt"), encoding="utf-8") as fh:
            rows = dict(ln.split("|", 1) for ln in fh.read().splitlines())
        self.assertTrue(rows["9984"].startswith("ソフトバンクグループ|prime|TOPIX Core30"))

    def test_2_orb_scan(self):
        code, out, err = self.r.run(tool("trader-scanner", "scan"), "orb", "--offline", CHARTS,
                                    "--now", "2026-12-08 10:00", "--json")
        doc = json.loads(out)
        self.assertEqual(code, 0, err)
        self.assertEqual(doc["counts"]["scanned"], 3)      # 6758 misses 2 bars by 10:00: still usable
        hit, = doc["hits"]
        self.assertEqual((hit["symbol"], hit["at"], hit["price"], hit["or_high"], hit["or_low"]),
                         ("9984", "9:25 AM", 3178.0, 3137.0, 3018.0))
        self.assertEqual(doc["as_of"], "2026-12-08 10:00 JST")

    def test_3_entry_exit_timemachine_budget_risk(self):
        code, out, _ = self.r.run(tool("trader-entry", "entry"), "check", "9984.T", "--offline", CHARTS,
                                  "--now", "2026-12-08 09:26", "--write")
        self.assertEqual(code, 0)
        self.assertIn("TRIGGERED 9:25 AM at ¥3178.00", out)
        self.assertIn("JST", out)
        e = self.r.read("trader/entry.json")
        self.assertEqual((e["symbol"], e["bar_index"], e["price"]), ("9984", 4, 3178.0))

        code, out, err = self.r.run(tool("trader-exit", "exit"), "plan", "--target", "1R", "--write",
                                    "--now", "2026-12-08 09:26")
        self.assertEqual(code, 0, err)
        p = self.r.read("trader/plan.json")
        # (3137 + 3018) / 2 = 3077.5, down to 9984's TOPIX 500 tick of 1 yen; flat by 15:20 Tokyo
        self.assertEqual((p["stop"], p["target"], p["flat_by"], p["market"]), (3077.0, 3279.0, "15:20", "jp"))

        code, out, err = self.r.run(tool("trader-timemachine", "timemachine"), "run", "--offline", SIXTY,
                                    "--now", "2026-12-08 09:26", "--json")
        self.assertEqual(code, 0, err)
        tm = json.loads(out)
        mc, h = tm["mc"], tm["history"]
        self.assertEqual((mc["pool_sessions"], mc["until"], mc["p_target"], mc["p_stop"]),
                         (59, "15:25", 0.3201, 0.3609))
        self.assertEqual((h["triggered"], h["target"], h["stop"], h["close"]), (32, 17, 12, 3))
        self.assertNotIn("12:00", tm["mc"]["band_times"])        # no bars in the lunch break

        code, out, err = self.r.run(tool("trader-budget", "size"), "--write", "trader/orders.json",
                                    "--now", "2026-12-08 09:26", "--json")
        s = json.loads(out)["sizing"]
        self.assertEqual((code, s["qty"], s["max_loss"]), (0, 100, 10100.0))   # one lot

        code, out, _ = self.r.run(tool("trader-risk", "check"), "--now", "2026-12-08 09:27")
        self.assertEqual(code, 0, out)
        self.assertIn("PASS", out)
        code, out, _ = self.r.run(tool("trader-risk", "check"), "--now", "2026-12-08 11:45")
        self.assertNotEqual(code, 0)
        self.assertIn("lunch break", out)

    def test_4_budget_refuses_a_lot_over_the_max_loss(self):
        r = Run({"market": "jp", "budget": 1000000})     # default TSE max loss: 10,000 yen
        with open(os.path.join(r.dir, "trader", "plan.json"), "w") as fh:
            json.dump({"symbol": "9984", "side": "buy", "date": "2026-12-08", "entry": 3178.0, "stop": 3077.0,
                       "target": 3279.0, "setup": "orb"}, fh)
        code, out, _ = r.run(tool("trader-budget", "size"), "--now", "2026-12-08 09:26")
        self.assertEqual(code, 1)
        self.assertIn("one lot (100 shares) risks ¥10,100", out)

    def test_5_risk_wants_whole_lots(self):
        r = Run({"market": "jp", "budget": 1000000, "max_loss_per_trade_usd": 15000})
        with open(os.path.join(r.dir, "trader", "orders.json"), "w") as fh:
            json.dump({"orders": [{"symbol": "9984", "side": "buy", "qty": "50", "type": "market",
                                   "time_in_force": "day", "order_class": "bracket",
                                   "take_profit_limit_price": "3279.00", "stop_loss_stop_price": "3077.00",
                                   "plan": {"entry": 3178.0, "stop": 3077.0, "target": 3279.0}}]}, fh)
        code, out, _ = r.run(tool("trader-risk", "check"), "--now", "2026-12-08 09:27")
        self.assertNotEqual(code, 0)
        self.assertIn("lots of 100", out)

    def test_7_do_not_buy_warnings(self):
        # Medrx (4586) had high-volume big up candles in late Nov 2026; Toyota (7203) none
        code, out, err = Run({"market": "jp"}).run(tool("trader-scanner", "scan"), "warn", "--offline",
                                                   os.path.join(JP, "daily3mo"), "--now", "2026-12-08 16:00",
                                                   "--json")
        self.assertEqual(code, 0, err)
        doc = {r["symbol"]: r for r in json.loads(out)["stocks"]}
        big = [x for x in doc["4586"]["warnings"] if x["pattern"] == "big_bull_volume"]
        self.assertEqual(big[-1]["date"], "2026-11-26")      # the same day research/pattern_lab.py flags
        self.assertEqual(doc["7203"]["warnings"], [])

    def test_7b_surge_fade_next_session_only(self):
        # research/discover.py: up 4%+, 20-day volatility over 3.5%, close in the top 20% of the range.
        # Medrx fired on 2026-12-01 (the same day the J-Quants data flags); it is about the next session only.
        def surge(now):
            code, out, err = Run({"market": "jp"}).run(tool("trader-scanner", "scan"), "warn", "--offline",
                                                       os.path.join(JP, "daily3mo"), "--now", now, "--json")
            self.assertEqual(code, 0, err)
            doc = {r["symbol"]: r for r in json.loads(out)["stocks"]}
            return [x["date"] for x in doc["4586"]["warnings"] if x["pattern"] == "surge_fade"]
        self.assertEqual(surge("2026-12-01 16:00"), ["2026-12-01"])
        self.assertEqual(surge("2026-12-02 16:00"), [])
        self.assertEqual(surge("2026-12-01 14:00"), [])        # the day's bar is not complete yet

    def test_7c_dip_regime(self):
        # synthetic TOPIX ETF closes: flat at 3000, then down 0.35 % a day for the last 20 sessions
        def regime(now):
            code, out, err = Run({"market": "jp"}).run(tool("trader-scanner", "scan"), "regime", "--offline",
                                                       os.path.join(JP, "regime"), "--now", now, "--json")
            self.assertEqual(code, 0, err)
            return json.loads(out)
        doc = regime("2026-11-24 16:00")
        self.assertTrue(doc["dip_regime"])
        self.assertAlmostEqual(doc["change_20d"], -0.07, places=4)
        self.assertFalse(regime("2026-10-28 16:00")["dip_regime"])
        code, out, _ = Run().run(tool("trader-scanner", "scan"), "regime", "--offline", os.path.join(JP, "regime"),
                                 env_market="us")
        self.assertNotEqual(code, 0)                            # US market: refused

    def test_6_alerts_clock(self):
        code, out, _ = Run().run(tool("trader-alerts", "alerts"), "clock", "--now", "2026-12-31 10:00")
        self.assertIn("Year-end holiday", out)
        self.assertIn("Next open: 2027-01-04 09:00 Tokyo", out)


if __name__ == "__main__":
    unittest.main()
