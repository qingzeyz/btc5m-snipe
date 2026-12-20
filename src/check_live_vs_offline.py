"""Check the real-time model (snipe_model.py) against the offline pipeline tick by tick on one day of data.

核对实时版 M10（snipe_model.py）和离线版（model_events + features + train_m10.extra_features）是否一致。

做法：取一天的数据目录（build_long.py 的输出），把币安逐笔、现货买一卖一、永续、Predict 盘口按时间合成一条流，一条一条喂给实时版；
在离线事件表的每个决策时刻调用实时版，逐项比较 54 个输入、M10 的预测和方向，同时量每次调用的耗时。
用法：python src/check_live_vs_offline.py data/processed/long/date=YYYY-MM-DD [轮数，默认 10]
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import Book, flip, make_features  # noqa: E402
from model_data import MR, load_seconds  # noqa: E402
from model_events import build  # noqa: E402
from snipe_model import SnipeModel  # noqa: E402
from train_m10 import FEED_E_PLUS, extra_features  # noqa: E402

FROZEN = MR / "frozen"


def main():
    P = Path(sys.argv[1])
    n_rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    ev = build(force=True, src=P, par_file=FROZEN / "abs_params.npz")
    b = np.load(P / "book.npz")
    bk = Book({k: b[k] for k in ("ap", "bp", "a_s", "b_s")})
    ft = make_features(ev, bk, 100)
    ex = extra_features(ev, src=P)
    feats10 = ft["feats"] + ex
    names10 = [f[0] for f in feats10]
    assert names10 == json.load(open(FROZEN / "features_m10.json"))["names"], "特征列和冻结模型对不上"
    nR = int(ev["n_rounds"])
    r0 = max(nR - n_rounds, 0)
    sel = np.flatnonzero(ev["rid"] >= r0)
    t_start = int(ev["round_t0"][r0])
    X10 = np.column_stack([ft["Xg"][sel]] + [f[1][sel] for f in ex])
    ok10 = np.isfinite(X10).all(1)
    g10 = lgb.Booster(model_file=str(FROZEN / "m10_lgbm.txt"))
    yh10 = np.full(len(sel), np.nan)
    cols = list(range(X10.shape[1]))
    yh10[ok10] = (g10.predict(X10[ok10]) - g10.predict(flip(X10[ok10], cols, feats10))) / 2
    mv = ft["mv"][sel]
    K_ = ev["K"][sel]
    rd = pd.read_parquet(P / "rounds.parquet").set_index("t0").market_id
    mkt_of = {int(t): int(rd[t]) for t in ev["round_t0"][r0:]}
    ev_at = {int(T): i for i, T in enumerate(ev["T"][sel])}

    # ---- 实时版：每秒价格预热 + 逐条回放 ----
    model = SnipeModel(FROZEN)
    s0, psec, _ = load_seconds()
    seed_end = t_start - 400
    model.seed_seconds(seed_end - 86463, psec[seed_end - 86463 - s0:seed_end - s0 + 1])
    bn = np.load(P / "binance.npz")
    i0 = np.searchsorted(bn["T"], (seed_end + 1) * 1000)
    bT, bp_, bq, bs = bn["T"][i0:], bn["p"][i0:], bn["q"][i0:], bn["sell"][i0:]
    mids = np.array(sorted(mkt_of.values()))
    rows = np.flatnonzero(np.isin(b["mid"], mids) & (b["ex"] >= (t_start - 10) * 1000))
    rows = rows[np.argsort(b["ex"][rows], kind="stable")]
    bex, bmid = b["ex"][rows], b["mid"][rows]
    ap, a_s, bpx, b_s = b["ap"][rows], b["a_s"][rows], b["bp"][rows], b["b_s"][rows]
    plus = FEED_E_PLUS or 0                                   # 和离线一样：交易所时间 + 推送延迟才算“知道”
    model.spot_sample_ms = 0                                  # 历史现货数据本来就是 100 毫秒快照
    sb = np.load(P / "spot_book.npz"); k0 = np.searchsorted(sb["E"], (t_start - 30) * 1000)
    sE, sbid, sask, sbq, saq = sb["E"][k0:] + plus, sb["bid"][k0:], sb["ask"][k0:], sb["bq"][k0:], sb["aq"][k0:]
    pb = np.load(P / "perp_book.npz"); o = np.argsort(pb["E"], kind="stable")
    pT, pbid, pask = pb["E"][o] + plus, pb["bid"][o], pb["ask"][o]
    k0 = np.searchsorted(pT, (t_start - 30) * 1000); pT, pbid, pask = pT[k0:], pbid[k0:], pask[k0:]
    pt = np.load(P / "perp_trades.npz"); o = np.argsort(pt["E"], kind="stable")
    qT, qq, qs = pt["E"][o] + plus, pt["q"][o], pt["sell"][o]
    k0 = np.searchsorted(qT, (t_start - 30) * 1000); qT, qq, qs = qT[k0:], qq[k0:], qs[k0:]

    def ladder(pr, sz):
        return [[p / 100.0, float(s)] for p, s in zip(pr, sz) if p > 0]

    j = js = jp = jq = 0
    nb = len(bex)
    dx = np.full((len(sel), X10.shape[1]), np.nan)
    d10 = np.full(len(sel), np.nan)
    dir_ok = np.zeros(len(sel), bool)
    got = np.zeros(len(sel), bool)
    t_sig, t_trade = [], []
    for i in range(len(bT)):
        T = int(bT[i])
        while j < nb and bex[j] <= T:
            model.on_book(int(bmid[j]), int(bex[j]), ladder(ap[j], a_s[j]), ladder(bpx[j], b_s[j])); j += 1
        while js < len(sE) and sE[js] <= T:
            model.on_spot_book(int(sE[js]), float(sbid[js]), float(sask[js]), float(sbq[js]), float(saq[js])); js += 1
        while jp < len(pT) and pT[jp] <= T:
            model.on_perp_book(int(pT[jp]), float(pbid[jp]), float(pask[jp])); jp += 1
        while jq < len(qT) and qT[jq] <= T:
            model.on_perp_trade(int(qT[jq]), float(qq[jq]), bool(qs[jq])); jq += 1
        t = time.perf_counter_ns()
        model.on_trade(T, float(bp_[i]), float(bq[i]), bool(bs[i]))
        t_trade.append(time.perf_counter_ns() - t)
        if (i + 1 == len(bT) or bT[i + 1] != T) and T in ev_at:      # 这一毫秒的最后一笔，且是离线的决策时刻
            e = ev_at[T]
            t0 = T // 300_000 * 300
            t = time.perf_counter_ns()
            s = model.signal(mkt_of[t0], t0, float(K_[e]))
            t_sig.append(time.perf_counter_ns() - t)
            if s is None:
                continue
            got[e] = True
            dx[e] = model.features10(mkt_of[t0], t0, float(K_[e]))[0] - X10[e]
            d10[e] = s["yh10"] - yh10[e]
            off_dir = mv[e] if np.sign(yh10[e]) == mv[e] else 0
            dir_ok[e] = s["dir10"] == off_dir
    both = got & ok10
    print(f"回放 {len(mkt_of)} 轮：离线决策时刻 {len(sel):,} 个，离线可用 {ok10.sum():,}，实时给出信号 {got.sum():,}，两边都有 {both.sum():,}；"
          f"只有离线有 {(ok10 & ~got).sum()}，只有实时有 {(got & ~ok10).sum()}")
    if not both.any():
        sys.exit("没有可比较的时刻")
    a = np.abs(dx[both])
    print("各输入的差（实时 − 离线）的绝对值：最大 / 99.9% 分位")
    for k, nm in enumerate(names10):
        print(f"  {nm:<22} {a[:, k].max():.2e} / {np.quantile(a[:, k], 0.999):.2e}")
    dd = np.abs(d10[both])
    print(f"M10 预测的差：最大 {dd.max() * 100:.4f} 美分，99.9% 分位 {np.quantile(dd, 0.999) * 100:.4f} 美分，"
          f"超过 0.1 美分的占 {(dd > 0.001).mean():.3%}；方向一致 {dir_ok[both].mean():.3%}")
    q = lambda v, p: np.percentile(np.array(v) / 1000, p)      # noqa: E731
    print(f"耗时（微秒）：signal 中位 {q(t_sig, 50):.0f} / p99 {q(t_sig, 99):.0f}；on_trade 中位 {q(t_trade, 50):.1f} / p99 {q(t_trade, 99):.1f}")


if __name__ == "__main__":
    main()
