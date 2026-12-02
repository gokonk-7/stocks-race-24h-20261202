#!/usr/bin/env python3
"""Local replay harness for the stocks-race bot.

Replays the kit dev bars through main.py exactly as the make.fun harness
would (agent-fun/bars-replay/v1): hello -> one batch per minute -> done.
Fills follow sim/bars/engine.ts byte for byte (integer math): fee 10 bps,
slippage 5 bps, constant-product impact against the bar's open depth,
max_slippage vs latest close, decision checks in engine order, flatten at
the last close against c_depth.

Two modes:
  --subprocess  spawn `python3.13 -P -s main.py` and speak NDJSON on the wire
                (the authoritative check, incl. protocol + determinism)
  --module      import main.py and drive on_batch() in-process (fast, for tuning)

Window slicing: --start/--end bar indexes run a fresh $1000 from that bar
onwards (history builds from the slice start), for walk-forward validation.
Without slicing, the full 1440-bar dev window runs.

Usage:
  python3 tools/backtest.py [--subprocess|--module] [--start N] [--end N]
                            [--kit <kit dir>] [--seed S] [--quiet]
"""
import gzip
import importlib.util
import json
import math
import os
import subprocess
import sys
from math import gcd

BPS = 10_000
KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kit",
                   "stocks-race-24h-20261202-0400-kit")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYMBOLS = ["NVDAX", "QQQX", "SPYX", "TSLAX"]
START_CAPITAL = 1_000_000_000  # quote units (micro-USDC)


# ---------------------------------------------------------------- data
def load_bars(kit_dir):
    bars = {}
    for sym in SYMBOLS:
        rows = []
        with gzip.open(os.path.join(kit_dir, "dataset", "bars", f"{sym}.ndjson.gz"), "rt") as fh:
            for line in fh:
                r = json.loads(line)
                rows.append({
                    "symbol": sym, "t": int(r["t"]),
                    "o": int(r["o"]), "h": int(r["h"]), "l": int(r["l"]),
                    "c": int(r["c"]), "v": None,
                    "o_depth": [int(d) for d in r["o_depth"]],
                    "c_depth": [int(d) for d in r["c_depth"]],
                })
        bars[sym] = rows
    return bars


def build_hello(seed="1"):
    return {
        "type": "hello", "protocol": "agent-fun/bars-replay/v1", "seed": seed,
        "symbols": [
            {"symbol": s,
             "mint": {"NVDAX": "Xsc9qvGR1efVDFGLrVsmkzv3qi45LTBjeUKSPmx9qEh",
                      "QQQX": "Xs8S1uUs1zvS2p7iwtsG3b6fkhpvmwz4GYU3gWAmWHZ",
                      "SPYX": "XsoCS1TfEyfFhfvj8EtZ528L3CaKBDBRqRapnBbDF2W",
                      "TSLAX": "XsDoVfqeBukxuZHWhdvWHBhgEHjGNst4MLodqsJHzoB"}[s],
             "price_scale": 7, "qty_scale": 8} for s in SYMBOLS
        ],
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": str(START_CAPITAL)},
        "bar_interval": "1m",
        "first_close_ms": 1796097660000,
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 5000, "shorts": False, "leverage": False},
        "fees": {"fee_bps": 10, "slippage_bps": 5,
                 "min_notional_quote_units": "1000000"},
        "latency_bars": 1,
    }


# ---------------------------------------------------------------- pool (engine.ts BarsPool, exact)
class Pool:
    """Constant-product pool over hops in series; y kept as reduced fraction."""

    def __init__(self, yn, yd, kn, kd, unit=10 ** 6):
        g = gcd(yn, yd)
        self.yn, self.yd = yn // g, yd // g
        self.kn, self.kd = kn, kd
        self.unit = unit

    @classmethod
    def of(cls, depth, quote_scale):
        d = [x * 10 ** quote_scale for x in depth]
        prod = 1
        for x in d:
            prod *= x
        total = 0
        for i in range(len(d)):
            other = 1
            for j, x in enumerate(d):
                if j != i:
                    other *= x
            total += other
        g = gcd(prod, total)
        return cls(prod // g, total // g, (prod // g) ** 2, (total // g) ** 2)

    def buy(self, spend):
        yn2 = self.yn + spend * self.unit * self.yd
        return (self.yn * yn2 * self.kd, self.yd * self.yd * self.kn,
                Pool(yn2, self.yd, self.kn, self.kd, self.unit))

    def sell(self, value):
        t = self.kn * self.yd + value * self.unit * self.yn * self.kd
        return (t * self.yd, self.kd * self.yn * self.yn,
                Pool(self.kn * self.yn, t, self.kn, self.kd, self.unit))


def bars_value(qty, price):
    return qty * price * 10 ** 6 // 10 ** (8 + 7)


def buy_fill(notional, open_px, pool):
    spend = notional * (BPS - 10) // BPS
    num, den, after = pool.buy(spend)
    price = open_px * (BPS + 5) * num // (BPS * den)
    qty = spend * 10 ** (8 + 7) // (price * 10 ** 6)
    return price, spend, notional - spend, qty, after


def sell_fill(qty, open_px, pool):
    value = bars_value(qty, open_px)
    num, den, after = pool.sell(value)
    slipped = open_px * (BPS - 5) * den // (BPS * num)
    price = slipped if slipped >= 1 else 1
    gross = bars_value(qty, price)
    proceeds = gross * (BPS - 10) // BPS
    return price, gross, gross - proceeds, proceeds, after


# ---------------------------------------------------------------- replay engine
class Engine:
    def __init__(self, bars, start=0, end=None, seed="1"):
        self.bars = bars
        self.start, self.end = start, end if end is not None else 1440
        self.hello = build_hello(seed)
        self.cash = START_CAPITAL
        self.qty = {s: 0 for s in SYMBOLS}
        self.cost = {s: 0 for s in SYMBOLS}
        self.close = {s: None for s in SYMBOLS}
        self.close_depth = {s: None for s in SYMBOLS}
        self.used_ids = set()
        self.pending = []          # (order, seq, index, decided_close)
        self.fills_out = []        # protocol fills for next batch
        self.trades = 0
        self.fees = 0
        self.equity_curve = []     # (seq, equity) incl. start point
        self.action_log = []       # reply lines, for determinism checks
        self.rejections = {}
        self.round_trips = []    # (symbol, open_seq, close_seq, qty, cost, proceeds)
        self._open = {}          # symbol -> [qty, cost, open_seq]

    def equity(self):
        e = self.cash
        for s in SYMBOLS:
            if self.qty[s] and self.close[s] is not None:
                e += bars_value(self.qty[s], self.close[s])
        return e

    def account(self):
        return {
            "cash_quote_units": str(self.cash),
            "positions": [{"symbol": s, "qty": str(self.qty[s]),
                           "cost_quote_units": str(self.cost[s])}
                          for s in SYMBOLS if self.qty[s] > 0],
            "equity_quote_units": str(self.equity()),
        }

    def _value(self, sym, q, p):
        return q * p * 10 ** 6 // 10 ** 15

    def decide(self, orders, seq):
        is_last = seq == self.end - self.start - 1
        equity = self.equity()
        buys = 0
        bought_by = {s: 0 for s in SYMBOLS}
        sold_by = {s: 0 for s in SYMBOLS}
        open_syms = {s for s in SYMBOLS if self.qty[s] > 0}
        for index, order in enumerate(orders):
            sym = order.get("symbol")
            side = order.get("side")
            written = int(order.get("notional_quote_units" if side == "buy" else "qty", 0))
            amount, reject = written, None
            if index >= 16:
                reject = "max_orders_per_bar"
            elif order.get("client_id") in self.used_ids:
                reject = "duplicate_client_id"
            elif sym not in SYMBOLS:
                reject = "not_in_universe"
            elif written == 0:
                reject = "zero_amount"
            elif is_last:
                reject = "after_end"
            elif self.close[sym] is None:
                reject = "no_bar"
            elif side == "buy":
                cash_left = self.cash - buys
                held_value = self._value(sym, self.qty[sym], self.close[sym])
                bought = bought_by[sym]
                if amount == 0:
                    reject = "insufficient_cash" if cash_left <= 0 else "max_weight"
                elif amount < 1_000_000:
                    reject = "below_min_notional"
                elif amount > cash_left:
                    reject = "insufficient_cash"
                elif sym not in open_syms and len(open_syms) >= 10:
                    reject = "max_open_positions"
                elif (held_value + bought + amount) * BPS > 5000 * equity:
                    reject = "max_weight"
                if reject is None:
                    buys += amount
                    bought_by[sym] += amount
                    open_syms.add(sym)
            else:  # sell
                sold = sold_by[sym]
                available = self.qty[sym] - sold
                if amount == 0 or amount > available:
                    reject = "insufficient_position"
                elif amount != available and self._value(sym, amount, self.close[sym]) < 1_000_000:
                    reject = "below_min_notional"
                if reject is None:
                    sold_by[sym] += amount
            self.used_ids.add(order.get("client_id"))
            self.pending.append((order, seq, index, self.close[sym], reject, amount))

    def resolve(self, bar_by_sym):
        pools = {}
        for (order, seq, index, decided_close, reject, amount) in self.pending:
            sym, side = order["symbol"], order["side"]
            fill = {"client_id": order["client_id"], "symbol": sym, "side": side,
                    "status": "rejected", "reason": reject, "decided_bar": seq,
                    "fill_bar": seq + 1, "price": "0", "qty": "0",
                    "notional_quote_units": "0", "fee_quote_units": "0"}
            if reject is not None:
                self.rejections[reject] = self.rejections.get(reject, 0) + 1
                self.fills_out.append(fill)
                continue
            bar = bar_by_sym.get(sym)
            if bar is None:
                fill["reason"] = "no_bar"
                self.rejections["no_bar"] = self.rejections.get("no_bar", 0) + 1
                self.fills_out.append(fill)
                continue
            max_slip = int(order["max_slippage_bps"])
            pool = pools.get(sym) or Pool.of(bar["o_depth"], 6)
            if side == "buy":
                price, spend, fee, qty, after = buy_fill(amount, bar["o"], pool)
                if price * BPS > decided_close * (BPS + max_slip):
                    fill["reason"] = "max_slippage"
                    self.rejections["max_slippage"] = self.rejections.get("max_slippage", 0) + 1
                    self.fills_out.append(fill)
                    continue
                if qty == 0:
                    fill["reason"] = "zero_amount"
                    self.rejections["zero_amount"] = self.rejections.get("zero_amount", 0) + 1
                    self.fills_out.append(fill)
                    continue
                pools[sym] = after
                self.cash -= amount
                self.qty[sym] += qty
                self.cost[sym] += amount
                if sym not in self._open:
                    self._open[sym] = [0, 0, seq]
                self._open[sym][0] += qty
                self._open[sym][1] += amount
                self.trades += 1
                self.fees += fee
                fill.update(status="filled", price=str(price), qty=str(qty),
                            notional_quote_units=str(amount), fee_quote_units=str(fee))
            else:
                price, gross, fee, proceeds, after = sell_fill(amount, bar["o"], pool)
                if price * BPS < decided_close * (BPS - max_slip):
                    fill["reason"] = "max_slippage"
                    self.rejections["max_slippage"] = self.rejections.get("max_slippage", 0) + 1
                    self.fills_out.append(fill)
                    continue
                pools[sym] = after
                self.cash += proceeds
                op = self._open.get(sym)
                if op is not None:
                    share = op[1] * amount // op[0] if op[0] else 0
                    self.round_trips.append(
                        (sym, op[2], seq + 1, amount, share, proceeds))
                    op[0] -= amount
                    op[1] -= share
                    if op[0] <= 0:
                        del self._open[sym]
                self.cost[sym] = self.cost[sym] * (self.qty[sym] - amount) // self.qty[sym]
                self.qty[sym] -= amount
                self.trades += 1
                self.fees += fee
                fill.update(status="filled", price=str(price), qty=str(amount),
                            notional_quote_units=str(proceeds), fee_quote_units=str(fee))
            self.fills_out.append(fill)
        self.pending = []

    def flatten(self):
        last = {s: self.bars[s][self.end - 1] for s in SYMBOLS}
        for sym in SYMBOLS:
            if self.qty[sym] == 0:
                continue
            bar = last[sym]
            pool = Pool.of(bar["c_depth"], 6)
            price, gross, fee, proceeds, _ = sell_fill(self.qty[sym], bar["c"], pool)
            op = self._open.get(sym)
            if op is not None:
                self.round_trips.append(
                    (sym, op[2], self.end - 1, op[0], op[1], proceeds))
                del self._open[sym]
            self.cash += proceeds
            self.fees += fee
            self.qty[sym] = 0
            self.cost[sym] = 0

    def run(self, driver):
        n = self.end - self.start
        self.equity_curve.append((-1, START_CAPITAL))
        for k in range(n):
            idx = self.start + k
            bar_by_sym = {s: self.bars[s][idx] for s in SYMBOLS}
            # 1. resolve previous batch's orders at this bar's open
            self.resolve(bar_by_sym)
            # 2. bars close
            for s in SYMBOLS:
                self.close[s] = bar_by_sym[s]["c"]
                self.close_depth[s] = bar_by_sym[s]["c_depth"]
            batch = {"type": "batch", "seq": k, "t": bar_by_sym[SYMBOLS[0]]["t"],
                     "bars": [bar_by_sym[s] for s in SYMBOLS],
                     "fills": self.fills_out, "account": self.account()}
            self.fills_out = []
            self.equity_curve.append((k, self.equity()))
            orders = driver(batch)
            self.action_log.append(json.dumps(
                {"type": "reply", "seq": k, "orders": orders},
                separators=(",", ":")))
            self.decide(orders, k)
        # last batch's orders are rejected (after_end) by decide(); flatten now
        for (order, seq, index, dc, reject, amount) in self.pending:
            if reject is None:
                self.rejections["after_end"] = self.rejections.get("after_end", 0) + 1
        self.pending = []
        self.flatten()
        final_cash = self.cash
        self.equity_curve.append((n, final_cash))
        return self.report(final_cash)

    def report(self, final_cash):
        pnl = final_cash - START_CAPITAL
        peak, maxdd = START_CAPITAL, 0.0
        for _, eq in self.equity_curve:
            peak = max(peak, eq)
            maxdd = max(maxdd, (peak - eq) / START_CAPITAL)
        return {"net_pnl_usd": pnl / 1e6, "trades": self.trades,
                "maxdd": maxdd, "fees_usd": self.fees / 1e6,
                "final_cash_usd": final_cash / 1e6,
                "rejections": dict(self.rejections),
                "round_trips": self.round_trips,
                "equity_curve": self.equity_curve,
                "action_log": self.action_log}


# ---------------------------------------------------------------- drivers
def module_driver(main_path, params=None):
    spec = importlib.util.spec_from_file_location("bot_main", main_path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.join(os.path.dirname(main_path), "vendor"))
    spec.loader.exec_module(mod)
    if params:
        mod.PARAMS.update(params)
    hello = build_hello()
    from importlib import import_module
    mb = import_module("makefun_bars")
    state = mb.BarsState(hello)
    if getattr(mod, "on_hello", None):
        mod.on_hello(state)

    def drive(batch):
        state.apply_batch(batch)
        return state.to_orders(mod.on_batch(state, batch))
    return drive


def subprocess_driver(main_path, python="python3.13"):
    proc = subprocess.Popen(
        [python, "-P", "-s", main_path],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    proc.stdin.write(json.dumps(build_hello()) + "\n")
    proc.stdin.flush()

    def drive(batch):
        proc.stdin.write(json.dumps(batch) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("bot exited early; stderr: " + proc.stderr.read()
                               if proc.stderr else "bot exited early")
        msg = json.loads(line)
        assert msg["type"] == "reply" and msg["seq"] == batch["seq"], msg
        return msg["orders"]

    def close():
        proc.stdin.write(json.dumps(
            {"type": "done", "seq": 1440, "reason": "end_of_data",
             "account": {"cash_quote_units": "0", "positions": [],
                         "equity_quote_units": "0"}}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    drive.close = close
    return drive


def segment_pnl(curve, start, end):
    """Net PnL of a slice of the full-run equity curve (start/end are seqs)."""
    pts = [eq for (seq, eq) in curve if start <= seq <= end]
    if not pts:
        return None
    return (pts[-1] - pts[0]) / 1e6


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subprocess", action="store_true")
    ap.add_argument("--module", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--kit", default=KIT)
    ap.add_argument("--seed", default="1")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    bars = load_bars(args.kit)
    eng = Engine(bars, args.start, args.end, args.seed)
    main_path = os.path.join(REPO, "main.py")
    if args.subprocess:
        drv = subprocess_driver(main_path)
    else:
        drv = module_driver(main_path)
    rep = eng.run(drv)
    if args.subprocess:
        drv.close()
    if not args.quiet:
        print(f"window bars {args.start}..{args.end}  net PnL ${rep['net_pnl_usd']:+.4f}  "
              f"trades {rep['trades']}  maxDD {rep['maxdd'] * 100:.2f}%  "
              f"fees ${rep['fees_usd']:.4f}  rejections {rep['rejections']}")
        # 6h blocks of the equity curve
        for b in range(4):
            s0, s1 = b * 360, (b + 1) * 360
            p = segment_pnl(rep["equity_curve"], s0, s1)
            if p is not None:
                print(f"  block {b} bars {s0}..{s1}: PnL ${p:+.4f}")
    else:
        print(json.dumps({k: v for k, v in rep.items()
                          if k not in ("equity_curve", "action_log")}))
    return rep


if __name__ == "__main__":
    main()
