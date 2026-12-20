"""Generate a small synthetic dataset (1-second prices + three days of Predict / Binance data) for the end-to-end test.

合成一份很小的假数据（每秒价格 + 三天、每天 14 轮的 Predict 盘口和币安现货 / 永续），给端到端测试用。
盘口故意比真实概率慢 400 毫秒，所以重放会“赚钱”：这些数字没有任何意义，只用来检查流程能跑通。
用法：python tests/make_synthetic.py <输出目录>   （之后把环境变量 BTC5M_DATA 指到这个目录）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

root = Path(sys.argv[1]); rng = np.random.default_rng(7)
P = root / "processed"; (P / "binance_1s").mkdir(parents=True, exist_ok=True)
days1s = pd.date_range("2026-10-29", "2026-11-04")
s0 = int(days1s[0].tz_localize("UTC").timestamp()); n = len(days1s) * 86400
sig = 0.00012
lp = np.log(90000) + np.cumsum(rng.standard_t(4, n) * sig / np.sqrt(2))
close = np.round(np.exp(lp), 2)
for k, d in enumerate(days1s):
    sl = slice(k * 86400, (k + 1) * 86400)
    pd.DataFrame({"close": close[sl]}, index=np.arange(s0 + k * 86400, s0 + (k + 1) * 86400)).to_parquet(P / "binance_1s" / f"{d:%Y-%m-%d}.parquet")
L = P / "long"; L.mkdir(parents=True, exist_ok=True)
man = open(L / "manifest.jsonl", "w")
for day in ("2026-11-02", "2026-11-03", "2026-11-04"):
    d0 = int(pd.Timestamp(day, tz="UTC").timestamp())
    t0s = d0 + 12 * 3600 + 300 * np.arange(14)
    a, b = (t0s[0] - 400), (t0s[-1] + 700)            # 秒
    secs = np.arange(a, b)
    # 逐笔：每秒 ~20 笔，最后一笔等于该秒收盘价
    Ts, Ps, Qs, Ss = [], [], [], []
    for s in secs:
        c_prev, c = close[s - 1 - s0], close[s - s0]
        m = rng.integers(5, 30)
        tt = np.sort(rng.choice(1000, m, replace=False)); tt[-1] = max(tt[-1], 990)
        w = np.linspace(0, 1, m + 1)[1:]
        pp = np.round(c_prev + (c - c_prev) * w + rng.normal(0, 0.3, m), 2); pp[-1] = c
        Ts.append(s * 1000 + tt); Ps.append(pp); Qs.append(rng.exponential(0.05, m)); Ss.append(rng.random(m) < 0.5)
    T = np.concatenate(Ts).astype(np.int64); p = np.concatenate(Ps); q = np.concatenate(Qs); sell = np.concatenate(Ss)
    D = L / f"date={day}"; D.mkdir(exist_ok=True)
    np.savez(D / "binance.npz", E=T, T=T, r=T, p=p, q=q, sell=sell)
    np.save(D / "gaps.npy", np.zeros((0, 2), np.int64))
    price_at = lambda t: p[np.clip(np.searchsorted(T, t, "right") - 1, 0, None)]
    g = np.arange(a * 1000, b * 1000, 100)
    sp = price_at(g)
    np.savez(D / "spot_book.npz", E=g, r=g, bid=sp - 0.005, ask=sp + 0.005, bq=rng.exponential(2, len(g)), aq=rng.exponential(2, len(g)))
    pp_ = price_at(g + 60) + 5.0                                       # 永续稍领先
    np.savez(D / "perp_book.npz", T=g, r=g, E=g, bid=pp_ - 0.05, ask=pp_ + 0.05)
    gt = np.sort(rng.choice(np.arange(a * 1000, b * 1000), 40 * (b - a), replace=False))
    np.savez(D / "perp_trades.npz", T=gt, r=gt, E=gt, p=price_at(gt + 60) + 5, q=rng.exponential(0.1, len(gt)), sell=rng.random(len(gt)) < 0.5)
    # Predict Up 盘口：50 毫秒一帧，报价滞后真实概率 ~400 毫秒
    rows, mids, exs, aps, bps, ass, bss = [], [], [], [], [], [], []
    for t0 in t0s:
        K = close[t0 - 1 - s0]; mid = int(t0)
        fr = np.arange((t0 - 360) * 1000, (t0 + 360) * 1000, 50)
        tau = np.clip((t0 + 300) - (fr - 400) / 1000, 1, 300)
        pr = ndtr(np.log(price_at(fr - 400) / K) / (sig * np.sqrt(tau)))
        pr = np.where(fr < t0 * 1000, 0.5, pr)
        ask = np.clip(np.ceil(pr * 100 + 0.5), 2, 99).astype(np.int16); bid = np.clip(ask - 2, 1, 98).astype(np.int16)
        lv = np.arange(8, dtype=np.int16)
        ap = np.minimum(ask[:, None] + lv, 99); bp = np.maximum(bid[:, None] - lv, 1)
        mids.append(np.full(len(fr), mid)); exs.append(fr); aps.append(ap); bps.append(bp)
        ass.append(rng.uniform(20, 400, (len(fr), 8)).astype(np.float32)); bss.append(rng.uniform(20, 400, (len(fr), 8)).astype(np.float32))
        end = close[t0 + 299 - s0]
        rows.append(dict(t0=int(t0), market_id=mid, slug=f"btc-updown-5m-{t0}", start_price=float(K), end_price=float(end),
                         resolution="Up" if end >= K else "Down", price_source="official"))
    ex = np.concatenate(exs)
    np.savez(D / "book.npz", mid=np.concatenate(mids), ex=ex, r=ex, ap=np.concatenate(aps), bp=np.concatenate(bps),
             a_s=np.concatenate(ass), b_s=np.concatenate(bss))
    pd.DataFrame(rows).to_parquet(D / "rounds.parquet")
    man.write(json.dumps({"date": day}) + "\n")
man.close()
print(f"已生成 {root}")
