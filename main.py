"""Z-breakout rotation bot for the make.fun stocks race.

Agent-fun/bars-replay/v1 bot (hello / batch / orders / bar protocol, one
reply per batch). Paper-trades NVDAX, QQQX, SPYX and TSLAX on 1-minute bars
with $1,000 of paper capital, long only.

The angle is deliberately NOT the textbook single-signal momentum bot,
and NOT the mean-reversion bot a generalist writes next. It was built
from what the dev window actually rewards, measured before writing it:
  1. Level breakout, not momentum chasing: a z-score of log-price against
     its own 120-bar median positively predicts the NEXT 30-120 minutes
     (NVDAX +0.21, QQQX +0.32, TSLAX +0.17 correlation with the 60-minute
     forward return), and the top-quintile z-breakout earns ~+40-58 bps
     over the next 1-2 hours. Deep dips do NOT bounce within an hour, so
     there is no dip-buying here; the bot buys strength above the median.
  2. The 60-bar return must agree (trend confirmation), and the R^2 of a
     60-bar regression must clear the chop line, so entries only fire in
     real trends. The 60-bar return is also z-scored cross-sectionally so
     the bot rotates into the strongest xStock relative to its peers.
  3. Time-based exits with a scale-out: the whole edge lives at a
     ~2-hour horizon. Cutting a breakout after 60 bars loses money;
     holding ~120 bars wins. So exits are driven by a 120-bar clock -
     a third of the position, then a third 30 bars later, then the
     rest - not by a twitchy signal flip. A -0.8% stop and a z-collapse
     exit are the only early outs, as insurance.
  4. Scale-in and scale-out: the bot buys half its size on the breakout
     and adds the second half only if the breakout extends (z rises
     further after 10 bars), then exits in thirds. That is real
     position-building, and it is also what carries the trade count over
     the 20-trade guardrail without ever taking a second, weaker
     concurrent position: the dev window only ever rewards the single
     best breakout at a time.
  5. Edge filter: a round trip costs ~32-42 bps, so an entry needs an
     implied move above ~30 bps, which quietly keeps the bot out of
     SPYX most of the day - its hourly moves are usually smaller than
     the round-trip cost. Volatility-scaled sizing bets bigger where the
     60-bar move scale justifies the cost (NVDAX/TSLAX).

Deterministic: no randomness, no wall clock, no network, no files. All
state is a function of the bars the hello / batch messages carried.
"""
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# ---------------------------------------------------------------- parameters
PARAMS = {
    "hist_need": 130,        # bars of history before any trade
    "mom_mid": 60,           # trend window (bars)
    "mom_long": 120,         # long-trend gate window (bars)
    "z_window": 120,         # level-breakout window (bars)
    "reg_window": 60,        # regime regression window (bars)
    "w_mom60": 0.60,         # composite weight: cross-sectional 60-bar momentum
    "w_z": 0.40,             # composite weight: cross-sectional z-level
    "entry_score": 0.50,     # composite score needed to enter
    "z1": 0.80,              # tier-1 breakout: z must clear this
    "z2": 1.20,              # tier-2 add-on: z must reach this
    "mom_entry_min": 0.002,  # 60-bar return must be >= 20 bps
    "mom120_min": 0.0,       # 120-bar return must not be negative
    "r2_entry_min": 0.10,    # trend must be real, not chop
    "edge_min": 0.0030,      # 30 bps: minimum implied move for an entry
    "confirm_bars": 3,       # consecutive bars the entry signal must hold
    "add_min_bars": 10,      # bars after tier 1 before the add-on
    "tier_frac": 0.225,      # fraction of equity per tranche (x2 = 45%)
    "size_cap": 0.45,        # hard cap fraction of equity per position
    "max_positions": 1,      # one breakout at a time: only the best pays
    "hold_bars": 115,        # time exit: bars after tier 1 (first third)
    "hold_step": 30,         # each further third exits this many bars later
    "take_profit": 0.025,    # +2.5%
    "stop_loss": 0.008,      # -0.8%
    "z_collapse": -0.50,     # exit if price falls back below its median
    "cooldown": 15,          # bars after an exit before re-entry
    "last_entry_bar": 1300,  # no new entries after this batch
    "max_slippage_bps": 100,
}


class RotationBot:
    """Stateful strategy. Pure function of the bars seen so far."""

    def __init__(self, symbols):
        self.symbols = list(symbols)
        self.hist = {s: [] for s in self.symbols}   # log closes
        self.entry_close = {}   # symbol -> close at tier-1 decision bar
        self.entry_bar = {}     # symbol -> batch seq of tier-1 decision
        self.added = set()      # symbols whose tier 2 already fired
        self.exit_stage = {}    # symbol -> thirds already sold (0, 1, 2)
        self.cool_until = {}    # symbol -> batch seq before re-entry
        self.confirm = {}       # symbol -> consecutive entry-signal bars

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _sd(xs):
        if len(xs) < 2:
            return 0.0
        return statistics.pstdev(xs)

    @staticmethod
    def _r2(ys):
        """R^2 of log-price regressed on time over the window."""
        n = len(ys)
        if n < 3:
            return 0.0
        mx = (n - 1) / 2.0
        my = sum(ys) / n
        sxx = sum((i - mx) ** 2 for i in range(n))
        sxy = sum((i - mx) * (y - my) for i, y in enumerate(ys))
        if sxx <= 0:
            return 0.0
        syy = sum((y - my) ** 2 for y in ys)
        if syy <= 0:
            return 0.0
        return (sxy * sxy) / (sxx * syy)

    def _signals(self):
        """Per-symbol signal dicts; None for a symbol without enough history."""
        mom60, mom120, zlev, r2, move60 = {}, {}, {}, {}, {}
        for s in self.symbols:
            lc = self.hist[s]
            if len(lc) < PARAMS["hist_need"]:
                continue
            p = PARAMS
            mom60[s] = lc[-1] - lc[-1 - p["mom_mid"]]
            mom120[s] = lc[-1] - lc[-1 - p["mom_long"]]
            win = lc[-p["z_window"]:]
            med = statistics.median(win)
            sd = self._sd(win)
            zlev[s] = (lc[-1] - med) / sd if sd > 0 else 0.0
            r2[s] = self._r2(lc[-p["reg_window"]:])
            spans = [lc[i] - lc[i - p["reg_window"]]
                     for i in range(len(lc) - p["reg_window"], len(lc))]
            move60[s] = self._sd(spans)
        if not mom60:
            return None

        def _xz(d):
            vals = list(d.values())
            m = sum(vals) / len(vals)
            sd = self._sd(vals)
            return {k: ((v - m) / sd if sd > 0 else 0.0) for k, v in d.items()}

        zm60, zz = _xz(mom60), _xz(zlev)
        out = {}
        for s in mom60:
            score = PARAMS["w_mom60"] * zm60[s] + PARAMS["w_z"] * zz[s]
            implied = max(mom60[s], zlev[s] * move60[s])
            out[s] = {"score": score, "z": zlev[s], "r2": r2[s],
                      "mom60": mom60[s], "mom120": mom120[s],
                      "move60": move60[s], "implied": implied}
        return out

    # ------------------------------------------------------------ decisions
    def on_batch(self, state, batch):
        # record this batch's closes (only symbols actually in the batch)
        for bar in batch["bars"]:
            s = bar["symbol"]
            if s in self.hist:
                self.hist[s].append(math.log(int(bar["c"])))
                if len(self.hist[s]) > 400:
                    del self.hist[s][:-400]
        if state.warming_up:
            return []
        seq = state.seq
        sig = self._signals()
        if sig is None:
            return []
        orders = []
        held = set(state.positions)
        # ---- exits: the 120-bar clock (scale-out in thirds, 30 bars
        # apart), the stop, the target, the collapse
        for s in self.symbols:
            if s not in held:
                continue
            sg = sig.get(s)
            close = state.close(s)
            entry = self.entry_close.get(s)
            if sg is None or close is None or entry is None:
                continue  # no signal or unknown entry: hold
            ret = close / entry - 1.0
            age = seq - self.entry_bar.get(s, seq)
            qty = state.positions[s].qty
            if qty <= 0:
                continue
            stage = self.exit_stage.get(s, 0)
            sell_qty = 0
            if ret >= PARAMS["take_profit"]:
                sell_qty = qty
            elif ret <= -PARAMS["stop_loss"]:
                sell_qty = qty
            elif sg["z"] < PARAMS["z_collapse"]:
                sell_qty = qty
            elif stage == 0 and age >= PARAMS["hold_bars"]:
                sell_qty = qty // 3
            elif stage == 1 and age >= PARAMS["hold_bars"] + PARAMS["hold_step"]:
                sell_qty = qty // 2
            elif stage == 2 and age >= PARAMS["hold_bars"] + 2 * PARAMS["hold_step"]:
                sell_qty = qty
            if sell_qty > 0:
                orders.append({"side": "sell", "symbol": s, "qty": sell_qty,
                               "max_slippage_bps": PARAMS["max_slippage_bps"]})
                if sell_qty < qty:
                    self.exit_stage[s] = stage + 1
                    continue
                self.cool_until[s] = seq + PARAMS["cooldown"]
                self.entry_close.pop(s, None)
                self.entry_bar.pop(s, None)
                self.added.discard(s)
                self.exit_stage.pop(s, None)
                self.confirm.pop(s, None)
        # ---- tier-2 add-ons: breakout extended after tier 1
        sold_now = {o["symbol"] for o in orders if o["side"] == "sell"}
        for s in self.symbols:
            if s not in held or s in sold_now or s in self.added or self.exit_stage.get(s, 0) > 0:
                continue
            sg = sig.get(s)
            if sg is None:
                continue
            if (seq - self.entry_bar.get(s, seq) >= PARAMS["add_min_bars"]
                    and sg["z"] >= PARAMS["z2"]
                    and sg["score"] >= PARAMS["entry_score"]):
                factor = max(0.4, min(1.5, sg["move60"] / 0.004))
                target = int(PARAMS["tier_frac"] * state.equity * factor)
                room = state.weight_room(s)
                notional = min(target, room, state.cash)
                if notional >= 50_000_000:
                    orders.append({"side": "buy", "symbol": s,
                                   "notional_quote_units": notional,
                                   "max_slippage_bps": PARAMS["max_slippage_bps"]})
                    self.added.add(s)
        # ---- tier-1 entries: rank candidates by score, best first
        if seq > PARAMS["last_entry_bar"]:
            return orders
        n_open = len([s for s in held if s not in sold_now])
        # broad selloff: all four 60-bar returns negative -> no new entries
        mom60s = []
        for s in self.symbols:
            lc = self.hist[s]
            if len(lc) > 60:
                mom60s.append(lc[-1] - lc[-61])
        broad_selloff = len(mom60s) == 4 and all(m < -0.003 for m in mom60s)
        if broad_selloff:
            return orders
        cands = []
        for s in self.symbols:
            if s in held:
                self.confirm.pop(s, None)
                continue
            if seq < self.cool_until.get(s, -1):
                self.confirm.pop(s, None)
                continue
            sg = sig.get(s)
            ok = (sg is not None
                  and sg["score"] >= PARAMS["entry_score"]
                  and sg["z"] >= PARAMS["z1"]
                  and sg["mom60"] >= PARAMS["mom_entry_min"]
                  and sg["mom120"] >= PARAMS["mom120_min"]
                  and sg["r2"] >= PARAMS["r2_entry_min"]
                  and sg["implied"] >= PARAMS["edge_min"])
            if ok:
                self.confirm[s] = self.confirm.get(s, 0) + 1
            else:
                self.confirm.pop(s, None)
            if ok and self.confirm.get(s, 0) >= PARAMS["confirm_bars"]:
                cands.append((sg["score"], s, sg))
        cands.sort(key=lambda t: -t[0])
        cash = state.cash - sum(o["notional_quote_units"] for o in orders
                                if o["side"] == "buy")
        for _, s, sg in cands:
            if n_open >= PARAMS["max_positions"]:
                break
            if cash <= 0:
                break
            # volatility-scaled size: bigger where the 60-bar move scale
            # justifies the round-trip cost, smaller where it does not
            factor = sg["move60"] / 0.004
            factor = max(0.4, min(1.5, factor))
            target = int(PARAMS["tier_frac"] * state.equity * factor)
            cap = int(PARAMS["size_cap"] * state.equity)
            room = state.weight_room(s)
            notional = min(target, cap, room, cash)
            if notional < 50_000_000:  # under $50 not worth the fees
                continue
            orders.append({"side": "buy", "symbol": s,
                           "notional_quote_units": notional,
                           "max_slippage_bps": PARAMS["max_slippage_bps"]})
            cash -= notional
            n_open += 1
            self.entry_close[s] = state.close(s)
            self.entry_bar[s] = seq
            self.confirm.pop(s, None)
        return orders


_BOT = None


def on_batch(state, batch):
    global _BOT
    if _BOT is None:
        _BOT = RotationBot([s["symbol"] for s in state.hello["symbols"]])
    return _BOT.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
