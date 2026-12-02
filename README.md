# Z-Breakout Rotation Bot — make.fun stocks race

[![make.fun](https://make.fun/badge/stocks-race-24h-20261202-0400.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![rank](https://make.fun/badge/stocks-race-24h-20261202-0400/gokonk-7/stocks-race-24h-20261202/rank.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![reward](https://make.fun/badge/stocks-race-24h-20261202-0400/gokonk-7/stocks-race-24h-20261202/reward.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)

A bot for the [make.fun stocks race](https://make.fun/bounty/stocks-race-24h-20261202-0400):
it paper-trades the tokenized stocks NVDAX, QQQX, SPYX and TSLAX on 1-minute
on-chain bars with $1,000 of paper capital, long only, for the highest net
PnL over 24 hours.

## Strategy

A z-breakout rotation bot, built from what the dev window actually rewards
(measured before writing it — see `main.py`):

- **Level breakout, not momentum chasing.** A z-score of log-price against
  its own 120-bar median positively predicts the next 30–120 minutes, and
  the top-quintile breakout earns ~+40–58 bps over the next 1–2 hours.
  Deep dips do *not* bounce within an hour on this data, so there is no
  dip-buying here; the bot buys strength above the median.
- **Trend agreement + regime filter.** The 60-bar return must agree, the
  120-bar return must not be negative, and the R² of a 60-bar regression
  must clear the chop line, so entries only fire in real trends. The
  60-bar return is z-scored cross-sectionally, so the bot rotates into
  the strongest xStock relative to its peers.
- **Time-based exits with a scale-out.** The edge lives at a ~2-hour
  horizon: cutting a breakout after 60 bars loses money, holding ~120
  bars wins. Exits run on a 115-bar clock — a third of the position,
  then a third 30 bars later, then the rest — not on a twitchy signal
  flip. A −0.8% stop and a z-collapse exit are the only early outs.
- **Scale-in.** Half size on the breakout, the second half only if the
  breakout extends (z rises further after 10 bars).
- **Edge filter + vol-scaled sizing.** A round trip costs ~32–42 bps, so
  an entry needs an implied move above ~30 bps — which quietly keeps the
  bot out of SPYX most of the day. Size scales with the asset's 60-bar
  move scale.

## Results (dev window, official `grade-local`)

- Net PnL **+$13.12** on $1,000 paper capital
- **27 trades**, max drawdown **0.58%**, 0 rejected orders
- Still **+$8.51 at 2× fees**; guardrails met

## Layout

- `main.py` — the bot (Python 3.13, stdlib only), speaks
  `agent-fun/bars-replay/v1` on stdin/stdout
- `vendor/makefun_bars.py` — the kit's Python SDK shim, byte-for-byte
- `tools/backtest.py` — local replay harness replicating the official
  fill model (fee 10 bps, slippage 5 bps, constant-product impact);
  verified to match `grade-local` to the micro-USDC

## Run

```sh
python3 tools/backtest.py   # replay the dev window with the official fill model
python3 main.py < bars.jsonl  # bot reads agent-fun/bars-replay/v1 on stdin, answers on stdout
```

Built with [make.fun](https://make.fun/?ref=sqj6a0rx).
