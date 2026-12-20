"""Shared data helpers: 1-second Binance prices, volatility features, per-round sampling, data paths (BTC5M_DATA).

模型的公共数据：币安每秒价格、各种波动率估计、每轮抽样表。

约定：
  last[t]  = 第 t 秒 [t, t+1) 内最后一笔成交价（没成交就沿用上一秒）
  一轮 t0：开盘价 K = last[t0−1]，收盘价 = last[t0+299]，收盘 ≥ 开盘算 Up
  在“已过 s 秒”的时刻（t0+s），已知的最新价是 last[t0+s−1]，剩余 τ = 300 − s 秒
所有波动率估计只用到 last[t0+s−1] 为止的数据，不看未来。

数据目录：默认 <仓库根>/data，可用环境变量 BTC5M_DATA 改。
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BTC5M_DATA", ROOT / "data"))
PROC = DATA / "processed"
CACHE = PROC / "model_research"
MR = CACHE
LONG = PROC / "long"                                             # build_long.py 的输出：每个 UTC 日一个目录

RV_WIN = [30, 60, 120, 300, 900, 1800, 3600, 14400, 86400]      # 滚动窗口（秒）
EW_HL = [30, 60, 120, 300, 600, 1800]                           # 指数加权半衰期（秒）
GRID = np.arange(2, 298, 5)                                      # 每轮抽样的“已过秒数”：2, 7, …, 297 → 剩余 298 … 3 秒


def _recorded_seconds(d):
    """一份录制数据（binance.npz + gaps.npy）→ 每秒最后成交价，断线 / 睡眠 / 超过 60 秒没成交的地方是 NaN。"""
    bn = np.load(d / "binance.npz")
    sec = bn["T"] // 1000
    rec = pd.Series(bn["p"], index=sec).groupby(level=0).last()
    full = pd.Series(np.nan, index=np.arange(rec.index[0], rec.index[-1] + 1))
    full.loc[rec.index] = rec
    full = full.ffill()
    if (d / "gaps.npy").exists():
        for g0, g1 in np.load(d / "gaps.npy"):
            if g1 - g0 > 60_000 and g0 // 1000 <= full.index[-1]:
                full.loc[max(g0 // 1000, full.index[0]):min(g1 // 1000, full.index[-1])] = np.nan
    dt = np.diff(rec.index.to_numpy())
    for i in np.flatnonzero(dt > 60):
        full.loc[rec.index[i] + 1:rec.index[i + 1] - 1] = np.nan
    return full


def load_seconds(extra_dirs=()):
    """拼出一条连续的每秒价格，缺的地方是 NaN。返回 (起始秒, 价格数组, 录制段起始秒)。
    来源：processed/binance_1s/*.parquet 的每秒收盘价（fetch_binance_1s.py），再用 extra_dirs 里每个目录的
    binance.npz（逐笔）覆盖它们自己有的秒。"""
    files = sorted((PROC / "binance_1s").glob("*.parquet"))
    if not files:
        raise SystemExit(f"没有每秒价格：先运行 python src/fetch_binance_1s.py（写到 {PROC / 'binance_1s'}）")
    hist = pd.concat([pd.read_parquet(f) for f in files])["close"]
    hist = hist[~hist.index.duplicated()]
    recs = [_recorded_seconds(d) for d in extra_dirs if (Path(d) / "binance.npz").exists()]
    s0 = int(hist.index[0])
    s1 = int(max([int(hist.index[-1])] + [int(r.index[-1]) for r in recs]))
    rec_start = int(recs[0].index[0]) if recs else s1 + 1
    p = np.full(s1 - s0 + 1, np.nan)
    p[hist.index.to_numpy() - s0] = hist.to_numpy()
    for full in recs:
        v = full.to_numpy()
        i = full.index.to_numpy() - s0
        keep = ~np.isnan(v) & (i >= 0)           # 后来的数据只填它自己有的秒，不把别人的覆盖成缺失
        p[i[keep]] = v[keep]
    return s0, p, rec_start


def vol_features(p):
    """每秒一行的波动率特征（每秒方差，单位：对数收益率平方）。第 i 行只用到 p[i] 为止。"""
    lp = np.log(p)
    r = np.diff(lp, prepend=np.nan)
    r2 = pd.Series(r * r)
    out = {}
    for w in RV_WIN:
        out[f"rv{w}"] = r2.rolling(w, min_periods=max(20, w // 3)).mean().to_numpy()
    for h in EW_HL:
        out[f"ew{h}"] = r2.ewm(halflife=h, min_periods=max(20, h), ignore_na=True).mean().to_numpy()
    # 双幂变差（对跳跃不敏感）：用 5 秒收益率，避免 1 秒里大量 0 把它压低
    r5 = lp - np.roll(lp, 5); r5[:5] = np.nan
    a5 = np.abs(r5)
    bp = pd.Series(a5 * np.roll(a5, 5))
    for w in (300, 900, 3600):
        out[f"bv{w}"] = (np.pi / 2) * bp.rolling(w, min_periods=w // 3).mean().to_numpy() / 5
    # 用 k 秒（重叠）收益率算的已实现方差（每秒）。1 秒收益率正自相关（方差比 60 秒 ≈ 1.65），
    # 1 秒口径会低估几十秒到几分钟的真实波动，所以要有更粗采样的版本。
    for k, wins in ((5, (300, 900, 3600)), (15, (900, 3600, 14400)), (30, (1800, 3600, 14400)), (60, (3600, 14400, 86400))):
        rk = lp - np.roll(lp, k); rk[:k] = np.nan
        sq = pd.Series(rk * rk)
        for w in wins:
            out[f"rv{k}s_{w}"] = sq.rolling(w, min_periods=w // 3).mean().to_numpy() / k
    # 原模型用的：过去 900 秒“美元变动”的标准差（用价格换算成对数口径后等价）
    d = np.diff(p, prepend=np.nan)
    out["sig_usd900"] = pd.Series(d).rolling(900, min_periods=300).std().to_numpy()
    # 动量：过去 k 秒的对数收益率
    for k in (1, 5, 15, 30, 60, 300):
        m = lp - np.roll(lp, k); m[:k] = np.nan
        out[f"mom{k}"] = m
    return pd.DataFrame(out), r


def official_labels():
    """官方结果（Series：index = t0，值 1 = Up）。来源：长样本每天的 rounds.parquet。
    没有官方结果的轮次用币安价推出的结果代替（build() 里的 y_bn）。"""
    ys = []
    for f in sorted(LONG.glob("date=*/rounds.parquet")):
        if not f.exists():
            continue
        rd = pd.read_parquet(f, columns=["t0", "resolution"])
        rd = rd[rd.resolution.isin(["Up", "Down"])]
        ys.append(pd.Series((rd.resolution == "Up").astype(float).to_numpy(), index=rd.t0.to_numpy()))
    if not ys:
        return pd.Series(dtype=float)
    y = pd.concat(ys)
    return y[~y.index.duplicated(keep="last")]


def build(force=False):
    """每轮 × 抽样点一行的表，带全部特征。结果缓存。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "abs_panel.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)
    s0, p, rec_start = load_seconds()
    feat, r = vol_features(p)
    lp = np.log(p)
    r2 = np.where(np.isnan(r), np.nan, r * r)
    c2 = np.nancumsum(r2); cn = np.cumsum(~np.isnan(r2))
    yoff = official_labels()
    t0s = np.arange((s0 // 300 + 2) * 300, s0 + len(p) - 300, 300)
    rows = []
    for s in GRID:
        i = t0s + s - 1 - s0                 # 最新已知价格的下标
        iK = t0s - 1 - s0
        iF = t0s + 299 - s0
        tau = 300 - s
        d = pd.DataFrame({"t0": t0s, "s": s, "tau": tau, "S": p[i], "K": p[iK], "F": p[iF]})
        d["x"] = lp[i] - lp[iK]
        d["R"] = lp[iF] - lp[i]
        # 这一轮从 K 到收盘中间有没有缺数据
        d["nvalid"] = cn[iF] - cn[iK]
        # 未来剩余时间的已实现方差（每秒）——波动率预测的训练目标
        d["frv"] = (c2[iF] - c2[i]) / tau
        for h in (30, 100, 300):             # 固定长度的未来已实现方差，HAR 回归的目标
            j = np.minimum(i + h, len(p) - 1)
            d[f"frv{h}"] = np.where(cn[j] - cn[i] == h, (c2[j] - c2[i]) / h, np.nan)
        for c in feat.columns:
            d[c] = feat[c].to_numpy()[i]
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df = df[(df.nvalid == 300) & df.S.notna() & df.K.notna() & df.F.notna()].drop(columns="nvalid")
    df["y_bn"] = (df.F >= df.K).astype(float)
    df["y"] = df.t0.map(yoff)
    df["rec"] = df.t0 >= rec_start
    df["date"] = pd.to_datetime(df.t0, unit="s").dt.strftime("%Y-%m-%d")
    df["hour"] = (df.t0 % 86400) // 3600
    df = df.sort_values(["t0", "s"]).reset_index(drop=True)
    df.to_parquet(f)
    return df


if __name__ == "__main__":
    df = build(force=True)
    print(df.shape, df.date.min(), df.date.max())
    r = df.drop_duplicates("t0")
    print("轮数", len(r), "有官方结果", r.y.notna().sum(), "官方结果与币安价推出的一致率",
          (r.y == r.y_bn)[r.y.notna()].mean(), "币安口径平局", (r.F == r.K).sum())
    print(r.groupby("rec").size())
