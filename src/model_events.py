"""Event table: every Binance price change is a decision time, with lagged prices, flows, fair values and book row indices.

事件表：币安每次变价（毫秒级）作为一个决策时刻，配上
  - 币安过去各窗口的价格、主动买卖量；
  - 基础合理价（Φ，σ = 15 分钟每秒标准差）和 HAR 波动率 + 经验分布 + 动量的合理价，现在的和各滞后时刻的；
  - Predict 盘口在各时刻（决策前 D 毫秒、决策后 L 毫秒、再过 10 秒）的行号，用的时候再去盘口数组里取。
HAR / 经验分布参数（abs_params.npz）由 fit_pricing.py 拟合，应只用比事件表更早的数据。
"""
import sys
from pathlib import Path

import os

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).parent))
from model_data import PROC, load_seconds, vol_features  # noqa: E402

PAR = PROC / "model_research" / "abs_params.npz"
SHIFT = 42
LAGS = [50, 100, 250, 500, 1000, 2000, 5000, 10000, 30000]           # 币安价格的滞后（毫秒）
BOOK_D = [0, 60, 100, 200, 300, 500, 1000, 2000, 5000]               # 决策前多少毫秒的盘口
LAT = [0, 25, 50, 75, 100, 150, 165, 175, 190, 200, 210, 250, 290, 400]             # 订单到达延迟（毫秒）；165 ≈ 平台 150 毫秒吃单延迟 + 网络
if os.environ.get("LAT_MS"):                                         # 延迟细扫时临时换一组延迟档（缓存里存了档位，对不上会自动重建）
    LAT = [int(x) for x in os.environ["LAT_MS"].split(",")]
H = 10_000                                                           # 盯市：到达后 10 秒的中间价
MOM_MS = [1000, 5000, 15000, 30000, 60000, 300000]


class Fair1:
    """新模型的合理价：P(Up) = 1 − F((−x − m)/√(v̂τ))，F 是按 τ 分桶的经验分布，桶之间按 ln τ 线性插值（免得跨桶时跳一下）。"""

    def __init__(self, par, mom=True):
        self.q = par["u_q_mom"] if mom else par["u_q"]
        self.pg = par["q_grid"]
        tb = par["tau_bins"].astype(float)
        self.cent = np.log(np.sqrt(np.maximum(tb[:-1], 3) * tb[1:]))      # 各桶的几何中心（对数）

    def cdf_bucket(self, k, u):
        # 经验分布的左连续版本 P(U < u)，用分位数表反查
        return np.interp(u, self.q[k], self.pg, left=0.0, right=1.0)

    def __call__(self, x, sd, tau, m=0.0):
        u = (-x - m) / sd
        lt = np.log(np.clip(tau, 1e-3, None))
        k1 = np.clip(np.searchsorted(self.cent, lt), 1, len(self.cent) - 1)
        k0 = k1 - 1
        w = np.clip((lt - self.cent[k0]) / (self.cent[k1] - self.cent[k0]), 0, 1)
        c = np.empty(len(u))
        for k in range(len(self.cent) - 1):
            sel = k0 == k
            if sel.any():
                c[sel] = (1 - w[sel]) * self.cdf_bucket(k, u[sel]) + w[sel] * self.cdf_bucket(k + 1, u[sel])
        return 1 - c


# 平局（官方开盘价 = 结束价）链上按 50-50 结算（payoutNumerators=[1,1]），平台接口仍写 Up。
# build() 的结果多两列：pay_up = 事件所在那一轮 Up 每股结算拿回多少（Up 赢 1、Down 赢 0、平局 0.5；Down 每股 = 1 − pay_up），
# is_tie = 这一轮是不是平局。记账一律用 pay_up；win_up 仍是接口的结果（布尔），只给模型训练、校准用。
# TIE_MODE=old：平局按接口的 Up 记（旧算法，只作对照）。
TIE_MODE = os.environ.get("TIE_MODE", "half").lower()


def tie_t0s(rounds):
    """官方开盘价 = 结束价的轮（t0 集合）。只认官方价格（有 price_source 列时要以 official 开头）。"""
    sp = pd.to_numeric(rounds["start_price"], errors="coerce")
    ep = pd.to_numeric(rounds["end_price"], errors="coerce")
    tie = sp.notna() & (sp == ep)
    if "price_source" in rounds:
        tie &= rounds["price_source"].astype(str).str.startswith("official")
    return np.asarray(rounds["t0"][tie], np.int64)


def attach_payout(ev, rounds):
    up = np.asarray(ev["win_up"], bool).astype(float)
    tie = np.zeros(len(up), bool) if TIE_MODE == "old" else np.isin(np.asarray(ev["t0"], np.int64), tie_t0s(rounds))
    ev["pay_up"] = np.where(tie, 0.5, up)
    ev["is_tie"] = tie
    return ev


def build(force=False, src=None, **kw):
    if src is None:
        raise ValueError("src：一天的数据目录（book.npz / binance.npz / gaps.npy / rounds.parquet）")
    """_build 的结果 + pay_up / is_tie（每次现算，不进缓存）。"""
    ev = _build(force=force, src=src, **kw)
    rp = Path(src) / "rounds.parquet"
    return attach_payout(ev, pd.read_parquet(rp))


def _build(force=False, src=None, par_file=PAR, extra_T=None, tag=None, sec_cache=None, px_series=None):
    """src=某个目录（里面有 book.npz / binance.npz / gaps.npy / rounds.parquet）：对那份数据建事件表，缓存在该目录下。"""
    # extra_T：额外的决策时刻（毫秒），比如永续变动的时刻；这些时刻的“币安价”取当时最新的现货成交价。要配一个 tag 另存缓存。
    # px_series=(时间毫秒, 价格)：换一条价格序列当“币安价”（比如现货买一卖一的中间价）。决策时刻改成这条序列变价的时刻，
    # 各滞后价格、合理价也都用它算；主动买卖量仍用成交。每秒波动率仍用成交价的每秒序列。要配一个 tag 另存缓存。
    name = "events.npz" if tag is None else f"events_{tag}.npz"
    out_f = Path(src) / name
    if out_f.exists() and not force:
        c = dict(np.load(out_f, allow_pickle=False))
        if "lat" in c and list(c["lat"]) == LAT and "is_extra" in c:      # 延迟档改过就重建，免得列对不上
            return c
    extra = (Path(src),)
    P = Path(src)      # noqa: N806
    par = np.load(par_file)
    b = np.load(P / "book.npz")
    bn = np.load(P / "binance.npz")
    gaps = np.load(P / "gaps.npy")
    rd = pd.read_parquet(P / "rounds.parquet")
    bT, bp_, bq, bsell = bn["T"], bn["p"], bn["q"], bn["sell"]

    # ---- 每秒序列：原模型的 σ15 和 HAR 用的各尺度方差 ----
    if sec_cache is not None:          # 长样本逐天重放时，每秒序列和波动率特征整段只算一次
        s0, psec, feat = sec_cache
    else:
        s0, psec, _ = load_seconds(extra)
        feat, _ = vol_features(psec)
    sig_usd = feat["sig_usd900"].to_numpy()
    cols = [str(c) for c in par["har_cols"]]
    V = feat[cols].to_numpy().copy()
    refv = feat["rv30s_3600"].to_numpy()[:, None]
    V = np.where(np.isnan(V), refv, V)
    Lg = np.log(np.maximum(V, 0.02 * refv)) - par["har_mu"]
    hb = par["har_b"]                                  # [const, 14 个尺度, lnτ, ln²τ, sin24, cos24, sin12, cos12, 整点]
    nC = len(cols)
    har_base = hb[0] + Lg @ hb[1:1 + nC]               # 每秒一个值，还差 τ 项和时段项

    # ---- 轮次筛选 ----
    last = pd.Series(psec)
    rd = rd[rd.resolution.isin(["Up", "Down"])].copy()
    rd["bn_t0"] = [psec[t - s0 - 1] if 0 < t - s0 <= len(psec) else np.nan for t in rd.t0]
    rd["basis"] = (rd.bn_t0 - rd.start_price).shift(1).rolling(24, min_periods=3).median()
    nbook = pd.Series(b["mid"]).value_counts()
    rd["nbook"] = rd.market_id.map(nbook).fillna(0)
    lo, hi = rd.t0.to_numpy() * 1000 - 10_000, rd.t0.to_numpy() * 1000 + 305_000
    bad = np.zeros(len(rd), bool)
    for g0, g1 in gaps:
        bad |= (lo < g1) & (hi > g0)
    import os
    # 每轮至少要有这么多帧盘口才用。Predict 自 2026-10-19 起约 50 毫秒推一帧（每个市场 12 分钟里约 6,000 帧）；
    # 之前推得慢得多（约 1,700 帧），毫秒级的到达时刻在那些日子里分辨不出来，默认不用。
    rd["ok"] = ~bad & (rd.nbook > int(os.environ.get("MIN_FRAMES", 2000))) & rd.basis.notna()
    good = rd[rd.ok].sort_values("t0").reset_index(drop=True)

    # ---- 决策时刻：币安变价，每毫秒只留最后一笔 ----
    qT, qp = (bT, bp_) if px_series is None else (np.asarray(px_series[0], np.int64), np.asarray(px_series[1], float))
    lastms = np.r_[qT[1:] != qT[:-1], True]
    pm, Tm = qp[lastms], qT[lastms]
    chg = np.r_[True, np.diff(pm) != 0]
    T, px = Tm[chg], pm[chg]
    is_extra = np.zeros(len(T), bool)
    if extra_T is not None:
        xt = np.setdiff1d(np.unique(np.asarray(extra_T, np.int64)), T)
        xt = xt[(xt > qT[0]) & (xt < qT[-1])]
        xp = qp[np.searchsorted(qT, xt, "right") - 1]
        T = np.r_[T, xt]; px = np.r_[px, xp]; is_extra = np.r_[is_extra, np.ones(len(xt), bool)]
        o_ = np.argsort(T, kind="stable")
        T, px, is_extra = T[o_], px[o_], is_extra[o_]
    t0 = (T // 300_000) * 300
    tau = (t0 + 300) - T / 1000
    gi = good.set_index("t0")
    keep = np.isin(t0, gi.index.to_numpy()) & (tau >= 3) & (tau <= 299)
    T, px, t0, tau, is_extra = T[keep], px[keep], t0[keep], tau[keep], is_extra[keep]
    g = gi.loc[t0]
    rid = np.searchsorted(good.t0.to_numpy(), t0)
    K = g.start_price.to_numpy() + g.basis.to_numpy()
    mkt = g.market_id.to_numpy()
    win_up = (g.resolution.to_numpy() == "Up")
    isec = T // 1000 - 1 - s0                          # 最近一个走完的整秒
    sig0 = sig_usd[isec]
    ok = np.isfinite(sig0) & (sig0 > 0) & np.isfinite(har_base[isec])
    T, px, t0, tau, rid, K, mkt, win_up, isec, sig0, is_extra = (a[ok] for a in (T, px, t0, tau, rid, K, mkt, win_up, isec, sig0, is_extra))
    n = len(T)
    ev = {"T": T, "px": px, "tau": tau, "rid": rid, "K": K, "win_up": win_up, "sig0": sig0, "t0": t0, "is_extra": is_extra}

    def price_at(t):
        return qp[np.clip(np.searchsorted(qT, t, "right") - 1, 0, None)]

    # ---- 币安滞后价格、主动买卖量 ----
    pl = np.column_stack([price_at(T - w) for w in LAGS])
    ev["p_lag"] = pl
    sq = np.cumsum(np.where(bsell, -bq, bq)); aq = np.cumsum(bq)
    i_now = np.searchsorted(bT, T, "right") - 1
    for w in (100, 1000, 5000):
        i_w = np.searchsorted(bT, T - w, "right") - 1
        ev[f"sflow{w}"] = (sq[i_now] - sq[np.clip(i_w, 0, None)]).astype(np.float32)
        ev[f"vol{w}"] = (aq[i_now] - aq[np.clip(i_w, 0, None)]).astype(np.float32)
        ev[f"ntr{w}"] = (i_now - i_w).astype(np.float32)

    # ---- 合理价 ----
    def har_var(tau_, tsec):
        lt = np.log(tau_ / 100.0)
        h = (tsec % 86400) / 3600.0
        m = tsec % 3600
        seas = (hb[nC + 3] * np.sin(2 * np.pi * h / 24) + hb[nC + 4] * np.cos(2 * np.pi * h / 24)
                + hb[nC + 5] * np.sin(4 * np.pi * h / 24) + hb[nC + 6] * np.cos(4 * np.pi * h / 24)
                + hb[nC + 7] * ((m < 120) | (m > 3540)))
        return np.exp(har_base[isec] + hb[nC + 1] * lt + hb[nC + 2] * lt * lt + seas)

    f1 = Fair1(par, mom=True)
    f1n = Fair1(par, mom=False)
    lK = np.log(K)

    def mom_at(t, p_t, tau_):
        Z = np.column_stack([np.log(p_t / price_at(t - w)) for w in MOM_MS])
        return np.where(tau_ >= 20, Z @ par["mom_long"], Z @ par["mom_short"])

    def fairs(t, p_t, tau_):
        x_usd = p_t - K
        f0 = ndtr(x_usd / (sig0 * np.sqrt(tau_)))
        v = har_var(tau_, t / 1000.0)
        sd = np.sqrt(v * tau_)
        x = np.log(p_t) - lK
        fr = ndtr(x / (sd * par["rob"].mean()))          # 正态 + HAR 稳健尺度（最接近盘口的隐含波动率）
        fe = f1n(x, sd, tau_)                             # HAR + 经验分布
        fm = f1(x, sd, tau_, mom_at(t, p_t, tau_))        # HAR + 经验分布 + 动量
        return f0, fr, fe, fm, v

    f0, fr, fe, fm, v = fairs(T, px, tau)
    ev |= {"f0": f0, "fr": fr, "fe": fe, "fm": fm, "v_har": v}
    for nm in ("f0", "fr", "fe", "fm"):
        ev[nm + "_lag"] = np.empty((n, len(LAGS)), np.float32)
    for k, w in enumerate(LAGS):
        a0, ar, ae, am, _ = fairs(T - w, pl[:, k], tau + w / 1000)
        ev["f0_lag"][:, k], ev["fr_lag"][:, k], ev["fe_lag"][:, k], ev["fm_lag"][:, k] = a0, ar, ae, am

    # ---- 盘口行号 ----
    ranks = {m: i for i, m in enumerate(np.unique(b["mid"]))}
    bk = np.array([ranks[m] for m in b["mid"]], np.int64) << SHIFT | b["ex"]
    qr = np.array([ranks[m] for m in mkt], np.int64) << SHIFT

    def row_at(t):
        j = np.searchsorted(bk, qr | t, "right") - 1
        okj = (j >= 0) & ((bk[np.clip(j, 0, None)] >> SHIFT) == (qr >> SHIFT))
        return np.where(okj, j, -1).astype(np.int32)

    ev["jD"] = np.column_stack([row_at(T - d) for d in BOOK_D])
    ev["jL"] = np.column_stack([row_at(T + l) for l in LAT])
    # 盯市时刻：到达后 10 秒；剩余时间不够 10 秒的，取收盘前 0.5 秒（收盘后的盘口不算数）
    tend = (t0 + 300) * 1000
    ev["jH"] = np.column_stack([row_at(np.minimum(T + l + H, tend - 500)) for l in LAT])
    ev["j1s"] = row_at(T + 1000); ev["j2s"] = row_at(T + 2000); ev["j5s"] = row_at(T + 5000)
    ev["lat"] = np.array(LAT)
    ev["n_rounds"] = np.array(len(good))
    ev["round_t0"] = good.t0.to_numpy()
    ev["round_nbook"] = good.nbook.to_numpy()
    out_f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_f, **ev)
    return ev


if __name__ == "__main__":
    # 用法：python src/model_events.py data/processed/long/date=YYYY-MM-DD   （用 model_research/abs_params.npz）
    ev = build(force=True, src=sys.argv[1])
    print(f"事件 {len(ev['T']):,} 个，{int(ev['n_rounds'])} 轮")
    for k in ("f0", "fr", "fe", "fm"):
        print(k, "对数损失", -np.mean(np.where(ev["win_up"], np.log(np.clip(ev[k], 1e-4, 1)), np.log(np.clip(1 - ev[k], 1e-4, 1)))).round(4))
