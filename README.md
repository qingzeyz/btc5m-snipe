# btc5m-snipe

The final strategy we used for stale-quote sniping on Predict.fun **BTC 5-minute Up/Down** markets: the frozen M10 order-book reaction model, the entry rule on top of it, and the offline pipeline that fits, trains, freezes and replays it on historical data.

> **Research code, no warranty.** Nothing here connects to an exchange or places orders. If you build an execution layer on top of it, you trade at your own risk. Check the platform's terms before automating anything.

**中文**：[中文说明见下方](#中文说明)

## Idea

Each Predict.fun BTC 5-minute market settles on the Binance BTCUSDT spot mid-price at the end of the round versus the start. When Binance moves, resting quotes on Predict take a few hundred milliseconds to be pulled. The strategy:

1. Keep a live view of Binance (spot trades, spot book ticker, USD-M perp trades and book ticker) and of the Predict order book of the current round.
2. On each spot price change, estimate where the Predict Up mid will be about 10 s later: the **signal price** `v` (model M10).
3. Take only in the direction of the move, only on strong moves, and only asks where `price + fee + margin ≤ v` (for Down, use `1 − v` against `1 − best Up bid`). Send an IOC limit order. Hold to settlement.

The platform delays taker orders by a fixed speed bump (`market.speedBump.delayMs`, 150 ms when this was written) while makers can cancel instantly. So the replay fills every order against the **real book at decision time + network + speed bump**, by exchange timestamp, under two fill assumptions: *upper* (size on the last book before arrival) and *conservative* (size still there on the next book after arrival).

## Model M10

- **Fair value.** `P(Up) = 1 − F((−x − m) / √(v̂τ))`, where `x = ln(price / start price)`, `τ` = seconds left, `v̂` is a HAR-type variance forecast (several realised-variance horizons and time-of-day terms, QLIKE fit), `F` is the empirical distribution of standardised returns bucketed by `τ`, and `m` is a short-term momentum term (fitted separately for `τ ≥ 20` and `τ < 20`). Fitted once by `fit_pricing.py` into `abs_params.npz`.
- **54 inputs.** 34 from the Predict book and Binance spot (fair-value increments over 50 ms … 30 s, how much the book has moved, model-minus-book gap, micro-price, spread, sizes, imbalance, taker flow), plus 20 from the Binance spot book ticker (mid minus last trade, short mid changes, imbalance, spread) and the perp (mid changes, capped changes, perp moved more than spot, taker flow, volume).
- **Target.** Up mid 10 s later minus the Up mid 100 ms before the decision.
- **Training.** LightGBM with fixed hyper-parameters, trained only on events where the stale quote on the profitable side was still there 50 ms later (the only ones you could actually fill). Every row is also added flipped (Up ↔ Down), and the prediction is symmetrised: `ŷ = (g(x) − g(flip(x))) / 2`, `v = mid + ŷ`.
- **Direction.** Only trade when the sign of `ŷ` agrees with the direction of the last second of Binance.

## Entry rule (`strategy.py`)

| Parameter | Value |
|---|---|
| Change in the baseline fair value Φ((S − K)/(σ√τ)) over the last second, σ = 15-min std of 1-s moves | ≥ 3 ¢ |
| Time left in the round | ≥ 20 s |
| Margin after fee | 4 ¢ |
| Order | IOC limit at the highest tick with `price + fee + margin ≤ v`; levels above it are not taken |
| Limit price range | 0.02 – 0.98 |
| Skip the round | official start price far from Binance, or identical to the previous round and off Binance (stuck price feed) |

Fee: `2% × shares × min(p, 1 − p)`, deducted from the shares you receive. Ties (official start = end) pay 0.5 per share.

## Layout

```
src/
  snipe_model.py            real-time M10: feed ticks, call signal(); numpy + lightgbm only, no I/O
  strategy.py               the entry rule: decide() → side, IOC limit, shares; round_ok()
  fetch_binance_1s.py       download Binance BTCUSDT 1-s klines (public archive, SHA-256 checked)
  build_long.py             one directory per UTC day from purchased history (Predict book snapshots + Binance spot/perp)
  model_data.py             1-second price series, volatility features, data paths (BTC5M_DATA)
  fit_pricing.py            fit the fair-value parameters → abs_params.npz
  model_events.py           event table: every spot price change is a decision time
  features.py               the first 34 M10 inputs, the Up/Down flip, candidate orders
  train_m10.py              the other 20 inputs, fill/PnL accounting, train and freeze M10
  replay_long.py            replay the frozen M10 + entry rule day by day; summary report
  check_live_vs_offline.py  check snipe_model.py against the offline pipeline tick by tick
tests/
  test_basic.py             fast unit tests (no data)
  test_pipeline.py          end-to-end run on synthetic data (about 30 s)
  make_synthetic.py         the synthetic data generator
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
```

Data lives in `data/` under the repo root, or wherever `BTC5M_DATA` points. **No data and no trained model files are included.**

## Pipeline

```
processed/binance_1s/*.parquet       1-second Binance closes          ← fetch_binance_1s.py
processed/long/date=YYYY-MM-DD/      daily arrays                     ← build_long.py
processed/model_research/abs_params.npz                               ← fit_pricing.py
processed/model_research/frozen/     the frozen model                 ← train_m10.py
processed/model_research/long_rounds/  per-round replay results       ← replay_long.py run
```

```bash
python src/fetch_binance_1s.py --days 2026-09-01:2026-11-30
python src/build_long.py --days 2026-11-30:2026-10-19
python src/fit_pricing.py --until 2026-10-19              # fit only on data before the training days
python src/train_m10.py --days 2026-10-19:2026-11-10      # → frozen/ (+ train_days.json)
python src/check_live_vs_offline.py data/processed/long/date=2026-11-20
python src/replay_long.py run data/processed/long/date=* --new
python src/replay_long.py report --split 2026-11-20       # training days are left out by default
```

`build_long.py` expects purchased raw data under `data/raw/`: Predict book snapshots from Telonex (`raw/telonex/`), Binance spot/perp ticks and 100 ms book snapshots (`raw/cryptohft/`, `processed/hist/`), and the official start/end price and result of each round (`raw/fills/date=*/rounds.parquet`). See the docstring at the top of the file for the exact columns. To try the pipeline without any data, run `python tests/make_synthetic.py /tmp/synth` and set `BTC5M_DATA=/tmp/synth MIN_FRAMES=2000`.

The replay defaults to 210 ms from decision to arrival at the matching engine (network + speed bump), with 165 ms and 290 ms as sensitivity. Set it to your own measured latency.

### Using the real-time model

```python
from snipe_model import SnipeModel
from strategy import decide, round_ok

m = SnipeModel("data/processed/model_research/frozen")
m.seed_seconds(sec0, last_24h_closes)          # at least 20 minutes of 1-s closes
# stream: m.on_trade(...), m.on_spot_book(...), m.on_perp_book(...), m.on_perp_trade(...), m.on_book(...)
order = decide(m, market_id, t0, K, up_asks, up_bids, usd=10)   # K = official start price of the round
if order is not None and round_ok(...):
    ...  # your own execution layer: buy order.side, limit order.limit, order.shares shares, IOC
```

### Conventions that matter

- Fill de-duplication in the replay: within one round, the same price level can be taken at most up to its displayed size per 5 s; each order is capped at $100.
- Perp and spot book timestamps are exchange time + 2 ms (`FEED_E_PLUS`). Shifting them earlier peeks at the future.
- Freeze every parameter before you look at the test period. Keep the pricing fit, the training days and the test days apart.

## License

MIT © 2026 Quincy, see `LICENSE`.

---

## 中文说明

我们在 Predict.fun **BTC 5 分钟涨跌盘**上抢旧报价时最终使用的策略：冻结的 M10 盘口反应模型、它之上的出手规则，以及拟合、训练、冻结、在历史数据上重放它的离线流程。

> **研究代码，不作任何保证。** 这里不连任何交易所、不下单。自己在上面接下单层的，风险自负；自动化之前先看平台条款。

### 思路

Predict.fun 的 BTC 5 分钟盘按币安 BTCUSDT 现货买一卖一中间价结算（结束时对比开始时）。币安一动，Predict 盘口上挂着的旧报价要几百毫秒才撤。策略是：

1. 实时维护币安（现货逐笔、现货买一卖一、U 本位永续逐笔和买一卖一）和这一轮 Predict 盘口的状态。
2. 每次现货变价时，估计约 10 秒后 Predict 的 Up 中间价会到哪里：**信号价** `v`（模型 M10）。
3. 只顺着这次变动的方向、只在变动够大时出手，只吃“价格 + 手续费 + 边际 ≤ v”的档（买 Down 时用 `1 − v` 对 `1 − Up 买一`），下 IOC 限价单，持有到结算。

平台对吃单有固定的减速带（`market.speedBump.delayMs`，写这份代码时是 150 毫秒），挂单方撤单不受影响。所以重放里每一单都按**决策时刻 + 网络 + 减速带之后的真实盘口**成交（按交易所时间），分两种口径：*原*（到达前最后一本盘口上的量）和*保守*（到达后下一本盘口上还在的量）。

### M10 模型

- **合理价**：`P(Up) = 1 − F((−x − m) / √(v̂τ))`，`x = ln(现价 / 开盘价)`，`τ` 是剩余秒数，`v̂` 是 HAR 型方差预测（多个时间尺度的已实现方差加一天内时段项，按 QLIKE 拟合），`F` 是按 `τ` 分桶的标准化收益率经验分布，`m` 是短期动量项（`τ ≥ 20` 和 `τ < 20` 分开拟合）。由 `fit_pricing.py` 拟合一次，存成 `abs_params.npz`。
- **54 个输入**：34 个来自 Predict 盘口和币安现货（50 毫秒到 30 秒各段的合理价增量、盘口自己已经动了多少、模型和盘口的差、微观价格、价差、挂单量、失衡、主动买卖量），再加 20 个来自币安现货买一卖一（中间价减成交价、短时中间价变动、失衡、价差）和永续（中间价变动、封顶的变动、永续比现货多走的部分、主动买卖量、成交量）。
- **目标**：10 秒后的 Up 中间价减去决策前 100 毫秒的 Up 中间价。
- **训练**：LightGBM，超参数事先定死；只用“顺向那一边的旧报价 50 毫秒后还在”的样本（只有这些真能成交）。每行再加一份 Up ↔ Down 翻面的，预测对称化：`ŷ = (g(x) − g(flip(x))) / 2`，`v = 中间价 + ŷ`。
- **方向**：`ŷ` 的符号和币安最近 1 秒的方向一致才出手。

### 出手规则（`strategy.py`）

| 参数 | 取值 |
|---|---|
| 基础合理价 Φ((S − K)/(σ√τ)) 这 1 秒的变化（σ = 15 分钟内每秒变动的标准差） | ≥ 3 美分 |
| 这一轮剩余时间 | ≥ 20 秒 |
| 扣掉手续费后的边际 | 4 美分 |
| 下单 | IOC 限价，限价 = 满足“价 + 手续费 + 边际 ≤ v”的最高一档，更贵的档不吃 |
| 限价范围 | 0.02 – 0.98 |
| 整轮不出手 | 官方开盘价和币安差太多，或和上一轮一模一样且和币安对不上（价格源卡住） |

手续费 = 2% × 股数 × min(价, 1 − 价)，从到手的股数里扣。平局（官方开盘价 = 结束价）每股按 0.5 结算。

### 文件

```
src/
  snipe_model.py            实时版 M10：逐笔喂行情，调用 signal()；只依赖 numpy 和 lightgbm，不做任何读写网络
  strategy.py               出手规则：decide() → 买哪边、IOC 限价、股数；round_ok() 判断这一轮能不能做
  fetch_binance_1s.py       下载币安 BTCUSDT 每秒 K 线（公开归档，校验 SHA-256）
  build_long.py             把购买的历史数据（Predict 盘口快照 + 币安现货 / 永续）按 UTC 日打包
  model_data.py             每秒价格、波动率特征、数据路径（BTC5M_DATA）
  fit_pricing.py            拟合合理价参数 → abs_params.npz
  model_events.py           事件表：现货每次变价是一个决策时刻
  features.py               M10 的前 34 个输入、Up / Down 翻面、列出会下的单
  train_m10.py              后 20 个输入、成交和盈亏记账、训练并冻结 M10
  replay_long.py            按天重放冻结的 M10 + 出手规则，汇总报告
  check_live_vs_offline.py  逐条核对 snipe_model.py 和离线流程是否一致
tests/
  test_basic.py             快速单元测试（不需要数据）
  test_pipeline.py          在合成数据上把整套流程跑一遍（约 30 秒）
  make_synthetic.py         合成数据生成器
```

### 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
```

数据放在仓库根目录的 `data/` 下，或者用环境变量 `BTC5M_DATA` 指到别处。**仓库里不含任何数据和训练好的模型文件。**

### 流程

```
processed/binance_1s/*.parquet       币安每秒收盘价          ← fetch_binance_1s.py
processed/long/date=YYYY-MM-DD/      每天的数组              ← build_long.py
processed/model_research/abs_params.npz                      ← fit_pricing.py
processed/model_research/frozen/     冻结的模型              ← train_m10.py
processed/model_research/long_rounds/  逐轮重放结果          ← replay_long.py run
```

```bash
python src/fetch_binance_1s.py --days 2026-09-01:2026-11-30
python src/build_long.py --days 2026-11-30:2026-10-19
python src/fit_pricing.py --until 2026-10-19              # 只用训练日之前的数据拟合
python src/train_m10.py --days 2026-10-19:2026-11-10      # → frozen/（含 train_days.json）
python src/check_live_vs_offline.py data/processed/long/date=2026-11-20
python src/replay_long.py run data/processed/long/date=* --new
python src/replay_long.py report --split 2026-11-20       # 默认剔除训练日
```

`build_long.py` 需要 `data/raw/` 下的购买数据：Telonex 的 Predict 盘口快照（`raw/telonex/`）、币安现货 / 永续逐笔和 100 毫秒盘口快照（`raw/cryptohft/`、`processed/hist/`），以及每一轮的官方开盘价、结束价和结果（`raw/fills/date=*/rounds.parquet`）。具体的列见文件开头的说明。没有数据也想先跑一遍：`python tests/make_synthetic.py /tmp/synth`，再设 `BTC5M_DATA=/tmp/synth MIN_FRAMES=2000`。

重放默认按决策到撮合引擎 210 毫秒（网络 + 减速带）记，另给 165、290 毫秒做敏感性。请换成自己实测的延迟。

### 实时用法

```python
from snipe_model import SnipeModel
from strategy import decide, round_ok

m = SnipeModel("data/processed/model_research/frozen")
m.seed_seconds(sec0, last_24h_closes)          # 至少 20 分钟的每秒收盘价
# 行情流：m.on_trade(...)、m.on_spot_book(...)、m.on_perp_book(...)、m.on_perp_trade(...)、m.on_book(...)
order = decide(m, market_id, t0, K, up_asks, up_bids, usd=10)   # K = 这一轮的官方开盘价
if order is not None and round_ok(...):
    ...  # 自己的下单层：买 order.side，限价 order.limit，order.shares 股，IOC
```

### 口径

- 重放的成交去重：同一轮同一价位 5 秒内累计吃的量不超过显示的量；每单最多 100 美元。
- 永续和现货盘口按交易所时间 + 2 毫秒（`FEED_E_PLUS`）才算“知道”，往前挪等于偷看未来。
- 看检验段之前把所有参数定死；定价拟合段、训练日、检验日三段分开。

### 许可

MIT © 2026 Quincy，见 `LICENSE`。
