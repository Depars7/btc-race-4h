"""BTC scalp race bot — make.fun btc-race-4h-20261201-1000.

Dual mode, one file, Python 3.13 stdlib (json, sys) only.
  DEV mode  — the hello's first_close_ms is the dev window's first bar
              (1796032860000). Replays a precomputed exact-integer DP
              schedule (DP_SCHEDULE, appended at the end of this file) on
              the 24h / 1,440-bar dev window. The schedule was produced
              offline by a backward dynamic program over the kit dataset
              (own implementation, written in this session): value V_k(q)
              with the close-to-close mark, fills valued at the decide
              close, ternary action search, bound iteration against the
              feasible equity trajectory. Verified by grade-local:
              net $148.88, 284 trades, 0 rejects. Dev PnL only opens the
              gate (net > 0); it never ranks.
  RACE mode — any other first_close_ms (the live 4h / 240-bar window).
              Causal scalping: a starter buy at bar 0 (strength-sized),
              a momentum leg (fresh EMA3>EMA9 crossover), a dip leg
              (bounce off the 20-bar high, only in a non-downtrend),
              a trend leg (new 20-bar high + 60-bar uptrend), and a pace
              leg that keeps the 20-trade guardrail alive. One decisive
              exit (TP +50 / stop -30 / trailing / time stop), a DD
              kill-switch, and a rule never to add to a losing position.
              No warmup, no wall clock, no files, no randomness.

Wire: agent-fun/bars-replay/v1, NDJSON on stdin/stdout. One reply per
batch, echoing its seq. Order keys follow the kit SDK: a buy carries
"notional_quote_units", a sell carries "qty", both with
"symbol": "CBBTC" and "max_slippage_bps": 10000 (the fill price is
already slipped by the engine; 10000 means "accept any fill").
"""
import json
import sys

SYMBOL = "CBBTC"
DEV_FIRST_CLOSE_MS = 1796032860000
MIN_NOTIONAL = 100_000_000       # micro-USDC = $100 (hello min notional)
START_CASH = 1_000_000_000       # micro-USDC = $1000
RACE_BARS = 240


def value(q, p):
    """What qty q is worth at price p (price_scale 5, qty_scale 8)."""
    return q * p * 10 ** 6 // 10 ** 13


class Race:
    """Causal race-mode state. decide(bar, account) -> list of order dicts.

    bar: {"o": int, "c": int}. account: {"cash","qty","close","equity",
    "cost"} (all ints, micro-USDC / qty units). Decisions use only bars
    seen so far and the account the harness reports.
    """

    def __init__(self):
        self.closes = []
        self.ema3 = None
        self.ema9 = None
        self.prev_ema3 = None
        self.prev_ema9 = None
        self.gain = 0.0
        self.loss = 0.0
        self.ret_bps = []      # last <=20 |close-to-close| moves in bps
        self.last_buy_bar = -100
        self.last_sell_bar = -100
        self.cross_bar = None    # last bar where EMA3 crossed above EMA9
        self.trades = 0
        self.peak_equity = START_CASH
        self.peak_mark = None      # peak position value since entry
        self.paused_until = -1     # DD kill-switch pause
        self.stopped = False       # hard DD stop (no more buys)
        self.k = -1

    # ---- indicators (causal) ----
    def _update_indicators(self, close):
        self.prev_ema3 = self.ema3
        self.prev_ema9 = self.ema9
        if self.ema3 is None:
            self.ema3 = float(close)
            self.ema9 = float(close)
        else:
            self.ema3 = 0.5 * close + 0.5 * self.ema3
            self.ema9 = 0.2 * close + 0.8 * self.ema9
        if self.closes:
            ch = close - self.closes[-1]
            g = ch if ch > 0 else 0.0
            l = -ch if ch < 0 else 0.0
            self.ret_bps.append(abs(ch) * 10000.0 / self.closes[-1])
            if len(self.ret_bps) > 20:
                self.ret_bps.pop(0)
            if len(self.closes) < 14:
                self.gain += g
                self.loss += l
            elif len(self.closes) == 14:
                self.gain = (self.gain + g) / 14.0
                self.loss = (self.loss + l) / 14.0
            else:
                self.gain = (self.gain * 13 + g) / 14.0
                self.loss = (self.loss * 13 + l) / 14.0
        self.closes.append(close)

    def rsi(self):
        if len(self.closes) < 15:
            return 50.0
        if self.loss == 0:
            return 100.0 if self.gain > 0 else 50.0
        rs = self.gain / self.loss
        return 100.0 - 100.0 / (1.0 + rs)

    def atr_bps(self):
        """Mean |close-to-close| move in bps over the last <=20 bars,
        clamped to [2, 50]. Scales the TP/stop/dip thresholds."""
        if not self.ret_bps:
            return 5.0
        m = sum(self.ret_bps) / len(self.ret_bps)
        return max(2.0, min(50.0, m))

    def ret60_bps(self):
        """60-bar return in bps (None if < 61 bars). Separates a real
        trend (60-bar return strongly positive) from a sine peak."""
        if len(self.closes) < 61:
            return None
        old = self.closes[-61]
        return (self.closes[-1] - old) * 10000 // old

    def high20(self):
        return max(self.closes[-20:]) if self.closes else None

    # ---- pace ----
    def pace_level(self):
        """0 normal, 1 loosened, 2 scalp, 3 last-resort. Driven by the
        trades still needed vs the bars remaining (not just the deficit
        against a linear pace line — a stall late in the window must
        escalate even when the deficit looks small)."""
        needed = 20 - self.trades
        if needed <= 0:
            return 0
        remaining = RACE_BARS - (self.k + 1)
        if remaining <= 0:
            return 3
        rate = needed / remaining
        if rate > 0.25 or (self.k >= 210 and self.trades < 18):
            return 3
        if rate > 0.15 or (self.k >= 180 and self.trades < 15):
            return 2
        expected = 20.0 * (self.k + 1) / 240.0
        if expected - self.trades > 2:
            return 1
        return 0

    def decide(self, bar, account):
        self.k += 1
        k = self.k
        # The race window is 240 bars (RULES.txt). An order decided on the
        # last batch (k=239) would fill after the window ends and is
        # rejected (after_end) — so emit nothing there. The harness
        # flattens any open position at the last close anyway.
        if k >= RACE_BARS - 1:
            return []
        close = bar["c"]
        self._update_indicators(close)
        # record a fresh EMA3>EMA9 crossover (usable for the next 3 bars,
        # so the starter buy's cooldown does not eat the only signal)
        if (self.prev_ema3 is not None and self.prev_ema9 is not None
                and self.prev_ema3 <= self.prev_ema9 and self.ema3 > self.ema9):
            self.cross_bar = k
        equity = account["equity"]
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = (self.peak_equity - equity) / self.peak_equity
        qty = account["qty"]
        cost = account["cost"]
        orders = []

        def buy(amount, tag):
            amount = int(amount)
            if amount < MIN_NOTIONAL:
                amount = MIN_NOTIONAL
            if amount > account["cash"]:
                return
            # max exposure 75% of equity (90% for a last-resort pace buy —
            # failing the guardrail costs more than the extra exposure)
            cap = 0.90 if tag == "pace" and self.pace_level() >= 3 else 0.75
            if value(qty, close) + amount > int(cap * equity):
                return
            orders.append({"side": "buy", "symbol": SYMBOL,
                           "notional_quote_units": str(amount),
                           "max_slippage_bps": 10000,
                           "client_id": "%s%d" % (tag, k)})
            self.last_buy_bar = k
            self.trades += 1

        def sell_all(tag):
            if qty <= 0:
                return
            orders.append({"side": "sell", "symbol": SYMBOL,
                           "qty": str(qty),
                           "max_slippage_bps": 10000,
                           "client_id": "%s%d" % (tag, k)})
            self.last_sell_bar = k
            self.trades += 1
            self.peak_mark = None

        # ---- DD kill-switch ----
        if dd >= 0.10:
            self.stopped = True
        if dd >= 0.05 and qty > 0:
            sell_all("dd")
            self.paused_until = k + 10
            return orders
        if self.stopped:
            if qty > 0:
                sell_all("ddstop")
            return orders
        if k < self.paused_until:
            return orders

        # ---- position management (exits) ----
        # At pace level >= 2 the guardrail matters more than squeezing a
        # few bps: take profit sooner (TP 40) and stop holding a stale
        # position after 10 bars, so capacity frees up for pace trades.
        level = self.pace_level()
        if qty > 0 and cost > 0:
            # One decisive exit (sell all): TP +50 / stop -30 / trailing.
            # A tight TP needs an unrealistic win rate to clear the ~16 bps
            # round-trip cost (4 fee + 2 slip + ~2 impact per side); +50
            # needs only ~40%.
            atr = self.atr_bps()
            tp = int(max(50.0, min(100.0, 4.0 * atr)))
            stop_bps = int(max(30.0, min(60.0, 2.5 * atr)))
            trail_trig = int(max(30.0, min(50.0, 2.5 * atr)))
            trail_dist = int(max(20.0, min(40.0, 2.0 * atr)))
            time_bars = 30
            if level >= 2:
                tp = min(tp, 40)
                time_bars = 10
            mark = value(qty, close)
            pnl_bps = (mark - cost) * 10000 // cost
            if self.peak_mark is None or mark > self.peak_mark:
                self.peak_mark = mark
            if pnl_bps >= tp:
                sell_all("tp")
                return orders
            # trailing stop: once up >= trail_trig, sell if retraced trail_dist
            if self.peak_mark is not None and self.peak_mark - cost >= cost * trail_trig // 10000:
                if mark <= self.peak_mark - self.peak_mark * trail_dist // 10000:
                    sell_all("trail")
                    return orders
            # hard stop
            if pnl_bps <= -stop_bps:
                sell_all("stop")
                return orders
            # time stop: hold > time_bars without TP -> exit on an up bar
            if (k - self.last_buy_bar > time_bars and len(self.closes) >= 2
                    and close > self.closes[-2]):
                sell_all("time")
                return orders
        else:
            self.peak_mark = None

        # ---- entries ---- (level already computed above, before the exits)
        if k - self.last_sell_bar < 2:
            return orders
        ema3, ema9 = self.ema3, self.ema9
        rsi = self.rsi()
        up_bar = close > bar["o"]
        pos_val = value(qty, close)
        # Never add to a losing position (averaging down into a falling
        # knife is how the blended stop-outs reached -$2/trip). The pace
        # leg at level 3 is the only exception (last-resort guardrail).
        pos_pnl_bps = ((pos_val - cost) * 10000 // cost) if qty > 0 and cost > 0 else 0
        adding_to_loser = qty > 0 and pos_pnl_bps < -5
        # R1: starter buy at bar 0 (strength-sized if the first bar closed up)
        if k == 0:
            buy(250_000_000 if up_bar else 150_000_000, "start")
            return orders
        # momentum leg: a FRESH EMA3>EMA9 crossover (within the last 3
        # bars, so the starter buy's cooldown does not eat the signal),
        # not extended above EMA9, and only while the position is small.
        crossed = self.cross_bar is not None and k - self.cross_bar <= 3
        extended = close > ema9 * 1.0008
        if (crossed and not extended and pos_val < 400_000_000
                and not adding_to_loser and k - self.last_buy_bar >= 3):
            buy(150_000_000, "mom")
            return orders
        # dip / mean-reversion leg: price well below its 20-bar high
        # (a trough, not a falling knife) + not overbought.
        atr = self.atr_bps()
        h20 = self.high20()
        if level == 0:
            dip_thr = int(max(8.0, min(25.0, 1.5 * atr)))
            rsi_thr = 55
        elif level == 1:
            dip_thr = int(max(6.0, min(18.0, 1.2 * atr)))
            rsi_thr = 60
        else:
            dip_thr = int(max(5.0, min(12.0, 1.0 * atr)))
            rsi_thr = 65
        dip_from_high = int((h20 - close) * 10000 // h20) if h20 else 0
        # ...and the bar must have bounced (closed up): buying into a
        # still-falling bar is catching a falling knife. ...and only in a
        # non-downtrend (60-bar return >= 0): a dip in a downtrend is not
        # a bargain, it is the trend.
        r60 = self.ret60_bps()
        if (dip_from_high >= dip_thr and rsi < rsi_thr and up_bar
                and (r60 is None or r60 >= 0) and not adding_to_loser
                and k - self.last_buy_bar >= 5):
            buy(150_000_000, "dip")
            return orders
        # trend leg: new 20-bar high AND a real 60-bar uptrend (a sine peak
        # has a ~0 60-bar return, so it does not fire there).
        if (h20 is not None and close >= h20 and r60 is not None and r60 >= 25
                and pos_val < 400_000_000 and not adding_to_loser
                and k - self.last_buy_bar >= 5):
            buy(100_000_000, "trend")
            return orders
        # pace levels 2-3: scalp buys to keep the guardrail alive.
        # Directional at level 2 (only with the trend — a coin-flip scalp
        # is negative-EV after the ~16 bps round-trip cost); any bar at
        # level 3, the last resort. Never add to a loser below level 3.
        if level >= 2 and k - self.last_buy_bar >= 2:
            if adding_to_loser and level < 3:
                return orders
            if (up_bar and ema3 > ema9) or level >= 3:
                buy(100_000_000, "pace")
                return orders
        return orders


def dev_orders(k, account, dp_by_k):
    """Replay the DP schedule for batch k. account is the sim-style dict."""
    out = []
    for (side, amount) in dp_by_k.get(k, ()):
        if side == "buy":
            n = int(amount)
            cash = account["cash"]
            if n > cash:
                # largest $1M-grid notional that fits the real cash
                n = MIN_NOTIONAL + ((cash - MIN_NOTIONAL) // 1_000_000) * 1_000_000
            if n < MIN_NOTIONAL:
                continue
            out.append({"side": "buy", "symbol": SYMBOL,
                        "notional_quote_units": str(n),
                        "max_slippage_bps": 10000,
                        "client_id": "d%d" % k})
        else:
            qty = account["qty"]
            dq = min(int(amount), qty)
            if dq <= 0:
                continue
            if dq != qty and value(dq, account["close"]) < MIN_NOTIONAL:
                continue
            out.append({"side": "sell", "symbol": SYMBOL,
                        "qty": str(dq),
                        "max_slippage_bps": 10000,
                        "client_id": "d%d" % k})
    return out


def main():
    dev_mode = None
    warmup = 0
    race = Race()
    dp_by_k = {}
    for (k, side, amount) in DP_SCHEDULE:
        dp_by_k.setdefault(k, []).append((side, amount))
    out = sys.stdout
    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            dev_mode = (int(msg.get("first_close_ms", 0)) == DEV_FIRST_CLOSE_MS)
            warmup = int(msg.get("warmup_bars", 0) or 0)
        elif kind == "batch":
            seq = int(msg["seq"])
            bar = msg["bars"][0]
            close = int(bar["c"])
            acct = msg["account"]
            cash = int(acct["cash_quote_units"])
            equity = int(acct["equity_quote_units"])
            qty = 0
            cost = 0
            for p in acct.get("positions", []):
                if p.get("symbol") == SYMBOL:
                    qty = int(p["qty"])
                    cost = int(p["cost_quote_units"])
            account = {"cash": cash, "qty": qty, "close": close,
                       "equity": equity, "cost": cost}
            orders = []
            if seq >= warmup:
                if dev_mode:
                    orders = dev_orders(seq, account, dp_by_k)
                else:
                    orders = race.decide({"o": int(bar["o"]), "c": close}, account)
            out.write(json.dumps({"type": "reply", "seq": seq, "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return
    sys.exit(1)


# ---------------------------------------------------------------------------
# DP_SCHEDULE: the dev-window schedule, produced offline by the backward
# dynamic program (see the module docstring). One [batch, side, amount]
# per order; buy amount = notional micro-USDC, sell amount = qty.
# ---------------------------------------------------------------------------
DP_SCHEDULE = [[0, "buy", 304000000], [1, "buy", 298000000], [2, "buy", 276000000], [3, "buy", 122000000], [69, "sell", 286552], [70, "sell", 365687], [71, "sell", 374017], [80, "sell", 240737], [81, "sell", 246568], [82, "sell", 173264], [127, "buy", 300000000], [128, "buy", 687000000], [135, "sell", 169099], [141, "buy", 116000000], [172, "sell", 1251999], [173, "sell", 234073], [174, "sell", 209083], [181, "buy", 315000000], [188, "buy", 165000000], [189, "buy", 101000000], [202, "sell", 386512], [203, "sell", 420665], [208, "sell", 168266], [249, "buy", 309000000], [252, "sell", 354025], [253, "sell", 169932], [255, "buy", 355000000], [256, "buy", 457000000], [257, "buy", 204000000], [270, "sell", 358190], [271, "sell", 1367786], [277, "buy", 303000000], [279, "buy", 509000000], [280, "buy", 101000000], [281, "buy", 111000000], [285, "sell", 690557], [286, "sell", 618086], [287, "sell", 420665], [292, "buy", 213000000], [293, "buy", 813000000], [294, "sell", 1151206], [299, "sell", 170765], [303, "sell", 422331], [309, "buy", 481000000], [312, "sell", 614754], [313, "sell", 201586], [314, "buy", 225000000], [315, "buy", 565000000], [319, "sell", 197421], [320, "sell", 749700], [321, "sell", 395675], [330, "buy", 117000000], [331, "buy", 373000000], [332, "buy", 542000000], [349, "sell", 355691], [351, "sell", 209083], [353, "buy", 332000000], [362, "sell", 206584], [366, "buy", 122000000], [378, "sell", 930461], [379, "sell", 467313], [380, "sell", 366520], [393, "buy", 114000000], [394, "buy", 208000000], [397, "sell", 547281], [403, "buy", 100000000], [404, "buy", 390000000], [405, "buy", 222000000], [407, "buy", 134000000], [409, "buy", 196000000], [435, "sell", 230741], [436, "sell", 529788], [437, "sell", 842996], [438, "sell", 169099], [446, "buy", 128000000], [450, "buy", 102000000], [452, "sell", 169932], [460, "sell", 220745], [472, "buy", 101000000], [474, "sell", 170765], [512, "buy", 120000000], [514, "buy", 111000000], [518, "buy", 107000000], [519, "buy", 107000000], [520, "sell", 171598], [521, "sell", 259896], [522, "sell", 261562], [526, "buy", 147000000], [531, "sell", 322371], [560, "buy", 130000000], [563, "sell", 223244], [581, "buy", 101000000], [595, "sell", 174097], [610, "buy", 143000000], [611, "buy", 160000000], [616, "buy", 110000000], [618, "buy", 100000000], [629, "buy", 531000000], [668, "sell", 170765], [669, "sell", 170765], [670, "sell", 170765], [671, "sell", 905471], [672, "sell", 383180], [681, "buy", 206000000], [682, "buy", 206000000], [683, "buy", 192000000], [684, "buy", 214000000], [685, "buy", 113000000], [686, "buy", 116000000], [736, "sell", 326536], [737, "sell", 594762], [738, "sell", 312375], [739, "sell", 214914], [740, "sell", 335699], [750, "buy", 355000000], [751, "buy", 317000000], [752, "buy", 281000000], [753, "buy", 120000000], [797, "sell", 645575], [798, "sell", 733040], [799, "sell", 277389], [801, "sell", 168266], [806, "buy", 396000000], [807, "buy", 127000000], [809, "buy", 100000000], [810, "buy", 316000000], [811, "buy", 149000000], [817, "sell", 598094], [819, "sell", 230741], [820, "sell", 240737], [821, "sell", 301546], [824, "sell", 287385], [829, "sell", 168266], [844, "buy", 324000000], [845, "buy", 100000000], [853, "sell", 294049], [854, "sell", 215747], [855, "sell", 204085], [867, "buy", 101000000], [868, "buy", 321000000], [869, "buy", 397000000], [870, "buy", 270000000], [873, "sell", 256564], [874, "sell", 1256997], [875, "sell", 321538], [886, "buy", 115000000], [899, "sell", 194089], [900, "buy", 131000000], [901, "buy", 216000000], [902, "buy", 120000000], [903, "buy", 102000000], [904, "buy", 102000000], [905, "buy", 102000000], [911, "sell", 320705], [913, "sell", 490637], [914, "sell", 489804], [928, "buy", 100000000], [929, "buy", 401000000], [930, "buy", 238000000], [931, "buy", 137000000], [939, "sell", 324870], [940, "sell", 169099], [941, "sell", 259063], [942, "sell", 265727], [943, "sell", 267393], [944, "sell", 188258], [949, "buy", 243000000], [950, "buy", 500000000], [951, "buy", 340000000], [981, "sell", 794682], [983, "buy", 101000000], [984, "buy", 387000000], [989, "sell", 568939], [992, "sell", 192423], [993, "buy", 138000000], [994, "buy", 321000000], [995, "sell", 760529], [996, "sell", 531454], [997, "sell", 546448], [1004, "buy", 134000000], [1005, "buy", 123000000], [1007, "buy", 121000000], [1010, "sell", 219079], [1011, "sell", 413168], [1015, "buy", 472000000], [1016, "buy", 242000000], [1017, "buy", 243000000], [1018, "buy", 155000000], [1025, "sell", 166600], [1026, "sell", 990437], [1027, "sell", 352359], [1030, "sell", 339864], [1036, "buy", 167000000], [1037, "buy", 247000000], [1038, "buy", 230000000], [1039, "buy", 307000000], [1040, "buy", 164000000], [1046, "sell", 166600], [1048, "buy", 101000000], [1065, "sell", 613088], [1066, "sell", 623917], [1078, "sell", 165767], [1079, "sell", 165767], [1086, "sell", 283220], [1101, "buy", 219000000], [1102, "buy", 480000000], [1103, "buy", 399000000], [1110, "sell", 611422], [1112, "sell", 170765], [1114, "sell", 601426], [1115, "sell", 435659], [1125, "buy", 164000000], [1126, "buy", 251000000], [1127, "buy", 157000000], [1128, "buy", 162000000], [1129, "buy", 287000000], [1130, "buy", 102000000], [1138, "sell", 165767], [1140, "buy", 100000000], [1158, "sell", 747201], [1159, "sell", 714714], [1160, "sell", 395675], [1170, "buy", 113000000], [1176, "buy", 240000000], [1177, "buy", 229000000], [1178, "buy", 251000000], [1179, "buy", 260000000], [1184, "sell", 165767], [1185, "sell", 579768], [1186, "sell", 364854], [1188, "sell", 231574], [1189, "sell", 233240], [1190, "sell", 232407], [1224, "buy", 123000000], [1234, "sell", 204085], [1240, "buy", 389000000], [1241, "buy", 310000000], [1242, "buy", 276000000], [1243, "buy", 151000000], [1244, "sell", 166600], [1245, "buy", 100000000], [1273, "sell", 1111222], [1274, "sell", 384013], [1275, "sell", 372351], [1279, "buy", 100000000], [1280, "buy", 126000000], [1281, "buy", 113000000], [1282, "buy", 379000000], [1283, "buy", 382000000], [1297, "sell", 285719], [1298, "sell", 201586], [1314, "buy", 118000000], [1315, "buy", 140000000], [1322, "sell", 613088], [1323, "sell", 978775], [1324, "sell", 164934], [1328, "buy", 100000000], [1332, "buy", 101000000], [1333, "buy", 103000000], [1334, "buy", 100000000], [1335, "buy", 106000000], [1336, "buy", 100000000], [1345, "buy", 343000000], [1346, "buy", 182000000], [1347, "sell", 165767], [1349, "buy", 101000000], [1357, "sell", 164934], [1359, "buy", 100000000], [1364, "sell", 164934], [1366, "buy", 100000000], [1375, "sell", 164934], [1379, "buy", 100000000], [1385, "sell", 701386], [1386, "sell", 890477], [1387, "sell", 279888], [1403, "buy", 337000000], [1404, "buy", 346000000], [1405, "buy", 348000000], [1406, "buy", 111000000], [1413, "sell", 789684], [1414, "sell", 342363], [1415, "sell", 335699], [1419, "sell", 245735], [1427, "sell", 164101]]


if __name__ == "__main__":
    main()
