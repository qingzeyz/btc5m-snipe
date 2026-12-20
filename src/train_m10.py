"""Train and freeze M10 on daily long-history directories, plus the shared fill / PnL accounting used by replay_long.py.

在长样本的日目录上训练并冻结 M10；以及 replay_long.py 共用的现货买一卖一 / 永续输入和成交记账。

M10 = features.make_features 的 34 个输入（Predict 盘口 + 币安现货）+ 这里的 20 个（币安现货买一卖一 + 永续）。
目标 = 10 秒后 Up 的中间价 − 锚点中间价；只用“顺向旧报价 50 毫秒后还在”的样本；Up / Down 翻面加倍训练，
预测 = (g(x) − g(flip(x))) / 2。超参数 features.GBM 事先定死，不在检验段上调。
冻结目录（默认 processed/model_research/frozen/）里写：m10_lgbm.txt、features.json、features_m10.json、
abs_params.npz（从 model_research/ 拷来）、train_days.json（replay_long.py report 默认剔除这些天）。
训练日要早于之后检验的日子，也不要和 fit_pricing.py 的拟合段之后的检验段重叠。
用法：python src/train_m10.py --days 2026-11-01:2026-11-27
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
import model_events  # noqa: E402
from features import FEE, GBM, Q, Book, candidates, flip, make_features  # noqa: E402
from model_data import LONG, MR, load_seconds, vol_features  # noqa: E402

FROZEN = MR / "frozen"
# 历史数据（文件里带交易所推送时间 E）的永续盘口、永续逐笔、现货买一卖一：按 E + FEED_E_PLUS 毫秒才算“知道”。
# 用撮合时间 T 会比推送时间早几毫秒，等于提前用了还没推出来的数据。
_FEP = os.environ.get("FEED_E_PLUS", "2")
FEED_E_PLUS = None if _FEP.lower() == "off" else int(_FEP)
# 成交去重：同一轮、同一方向、同一价位，5 秒内累计吃的量不超过它显示的量，避免相邻两帧上的同一张旧报价被重复算成交。
PNL_STRICT = os.environ.get("PNL_STRICT", "1") != "0"
PERP_CAP = 2.5             # 永续变动封顶（美元）
# 手续费怎么进账：平台从到手股数里扣（到手 = 股数 × (1 − 2%×min(p,1−p)/p)），买入时不另付现金。
FEE_IN_SHARES = os.environ.get("FEE_MODE", "shares").lower() != "usd"


def fee_shares(sh_l, pp):
    """每单被平台扣掉的股数（逐档相加，最后一维是档）。"""
    return (FEE * sh_l * np.minimum(pp, 1 - pp) / np.where(pp > 0, pp, 1)).sum(-1)


def fee_cost(sh_l, pp, win):
    """每单的手续费成本（美元，持有到结算）：按股数扣时赢了少拿这些股（每股 $1）、输了不值钱；FEE_MODE=usd 时是另付的现金。"""
    if FEE_IN_SHARES:
        return win * fee_shares(sh_l, pp)
    return (FEE * sh_l * np.minimum(pp, 1 - pp)).sum(-1)


def fill_shares(ev, e, pp, ss, strict=None):
    """把每个候选事件逐档能吃的股数算出来，单笔不超过 Q 美元。返回 (sh_l, take_usd)，行序和 e 相同。
    strict=True（默认）时按时间先后处理，同一轮同一价位 5 秒内累计吃的量不超过显示的量。"""
    if strict is None:
        strict = PNL_STRICT
    if not strict:
        u = pp * ss; cum = np.cumsum(u, axis=1)
        take = np.clip(np.minimum(u, Q - (cum - u)), 0, None)
        return np.where(pp > 0, take / np.where(pp > 0, pp, 1), 0), take
    T, rid = ev["T"][e], ev["rid"][e]
    pc = np.round(pp * 100).astype(np.int64)
    sh_l = np.zeros(ss.shape, float)
    state = {}                                       # (轮, 价位) → [已吃数量, 上次吃的时间]
    for i in np.argsort(T, kind="stable"):
        budget = Q
        for k in range(pp.shape[1]):
            if budget <= 0:
                break
            if ss[i, k] <= 0:                        # 这一档没量（超限价，或保守口径下一帧没了）就看下一档，
                continue                             # 和 IOC 吃单一致
            key = (rid[i], pc[i, k]); st = state.get(key)
            taken = st[0] if st is not None and T[i] - st[1] <= 5000 else 0.0
            take = min(max(ss[i, k] - taken, 0.0), budget / pp[i, k])
            sh_l[i, k] = take
            if take > 0:
                state[key] = [taken + take, T[i]]; budget -= take * pp[i, k]
    return sh_l, sh_l * pp


def extra_features(ev, src):
    """M10 后 20 个输入（现货买一卖一 + 永续）。src = 一天的目录（build_long.py 的输出：binance.npz、spot_book.npz、
    perp_book.npz、perp_trades.npz）。带交易所时间 E 的数据按 E + FEED_E_PLUS 毫秒才算“知道”（推送路上的延迟）。
    返回 [(名字, 值, 翻面规则, 分组)]，接在 features.make_features 的 34 个后面。"""
    T, px = ev["T"], ev["px"]
    delta = norm.pdf((px - ev["K"]) / (ev["sig0"] * np.sqrt(ev["tau"]))) / (ev["sig0"] * np.sqrt(ev["tau"]))    # 合理价对币安价（美元）的斜率
    D_ = Path(src)
    bn = np.load(D_ / "binance.npz"); sT, sP = bn["T"], bn["p"]
    trade_at = lambda t: sP[np.clip(np.searchsorted(sT, t, "right") - 1, 0, None)]          # noqa: E731
    raw = np.load(D_ / "spot_book.npz")
    sb = {k_: raw[k_] for k_ in ("E", "bid", "ask", "bq", "aq")}          # 带交易所时间的 100 毫秒快照
    if FEED_E_PLUS is not None:
        sb["E"] = sb["E"] + FEED_E_PLUS
    E = sb["E"]; smid = (sb["bid"] + sb["ask"]) / 2
    i = np.clip(np.searchsorted(E, T, "right") - 1, 0, None)
    stale = T - E[i]
    okS = (stale >= 0) & (stale < 1000) & (T - 1000 >= E[0])
    mid_at = lambda t: smid[np.clip(np.searchsorted(E, t, "right") - 1, 0, None)]           # noqa: E731
    f = []
    nanS = lambda v: np.where(okS, v, np.nan)                                               # noqa: E731
    f.append(("现货中间价−成交价", nanS(delta * (smid[i] - px)), -1, "现货买一卖一"))
    for w in (100, 300, 1000):
        f.append((f"现货中间价变动{w}ms", nanS(delta * (smid[i] - mid_at(T - w))), -1, "现货买一卖一"))
    bq, aq = sb["bq"][i], sb["aq"][i]
    f.append(("现货挂单失衡", nanS((bq - aq) / np.maximum(bq + aq, 1e-9)), -1, "现货买一卖一"))
    f.append(("现货价差", nanS(sb["ask"][i] - sb["bid"][i]), 1, "现货买一卖一"))
    pb = np.load(D_ / "perp_book.npz")
    if "E" in pb.files and FEED_E_PLUS is not None:
        o_ = np.argsort(pb["E"], kind="stable"); pT = pb["E"][o_] + FEED_E_PLUS; pmid = ((pb["bid"] + pb["ask"]) / 2)[o_]
    else:
        pT = pb["T"]; pmid = (pb["bid"] + pb["ask"]) / 2
    perp_at = lambda t: pmid[np.clip(np.searchsorted(pT, t, "right") - 1, 0, None)]   # noqa: E731
    j = np.clip(np.searchsorted(pT, T, "right") - 1, 0, None)
    okP = (T - pT[j] >= 0) & (T - pT[j] < 1000) & (T - 1000 >= pT[0])
    nanP = lambda v: np.where(okP, v, np.nan)                                               # noqa: E731
    p0 = pmid[j]
    for w in (25, 50, 100, 250, 1000):
        d = p0 - perp_at(T - w)
        f.append((f"永续变动{w}ms", nanP(delta * d), -1, "永续"))
        if w <= 100:
            f.append((f"永续变动{w}ms·封顶", nanP(delta * np.clip(d, -PERP_CAP, PERP_CAP)), -1, "永续"))
    for w in (50, 250, 1000):
        f.append((f"永续多走{w}ms", nanP(delta * ((p0 - perp_at(T - w)) - (px - trade_at(T - w)))), -1, "永续"))
    pt = np.load(D_ / "perp_trades.npz")
    if "E" in pt.files and FEED_E_PLUS is not None:
        o_ = np.argsort(pt["E"], kind="stable"); pt = {"T": pt["E"][o_] + FEED_E_PLUS, "q": pt["q"][o_], "sell": pt["sell"][o_]}
    tT = pt["T"]
    cs = np.r_[0.0, np.cumsum(np.where(pt["sell"], -pt["q"], pt["q"]))]; cq = np.r_[0.0, np.cumsum(pt["q"])]
    i1 = np.searchsorted(tT, T, "right")
    for w in (100, 1000):
        i0 = np.searchsorted(tT, T - w, "right")
        # 取 6 位小数：全是买单时这个比值正好是 1，累计求和的浮点误差会让它变成 0.99999999，树模型会在这种毫无意义的缝里切一刀
        f.append((f"永续净买比{w}ms", nanP(np.round((cs[i1] - cs[i0]) / np.maximum(cq[i1] - cq[i0], 1e-9), 6)), -1, "永续"))
    i0 = np.searchsorted(tT, T - 1000, "right")
    f.append(("ln永续成交量1s", nanP(np.round(np.log1p(np.maximum(cq[i1] - cq[i0], 0)), 6)), 1, "永续"))
    return f


def pnl(ev, bk, b, V, dr, val, li, mg, mask, cons, strict=None):
    nR = int(ev["n_rounds"]); per, pm, usd_r = np.zeros(nR), np.zeros(nR), np.zeros(nR); usd = mk_t = mku = pn = 0.0
    nb = len(b["ex"])
    for side, e, pp, ss, qq in candidates(ev, bk, V, dr, val, li, mg, mask):
        ss = np.where(qq, ss, 0.0)
        if cons:
            j = ev["jL"][e, li]; jn = np.minimum(j + 1, nb - 1)
            same = (b["mid"][jn] == b["mid"][j]) & (jn > j)
            if side == 1:
                p2, s2 = b["ap"][jn] / 100.0, b["a_s"][jn]
            else:
                bpn = b["bp"][jn] / 100.0
                p2, s2 = np.where(bpn > 0, 1 - bpn, 0), b["b_s"][jn]
            ss = np.minimum(ss, ((np.abs(pp[:, :, None] - p2[:, None, :]) < 1e-9) * s2[:, None, :]).sum(2) * same[:, None])
        sh_l, take = fill_shares(ev, e, pp, ss, strict)
        sh, spent = sh_l.sum(1), take.sum(1)
        midH = bk.mid(ev["jH"][e, li])
        win = ev["pay_up"][e] if side == 1 else 1.0 - ev["pay_up"][e]
        ref = midH if side == 1 else 1 - midH
        if FEE_IN_SHARES:                            # 到手股数 = 股数 − 手续费股数；结算每股 $1，盯市每股 ref
            net = sh - fee_shares(sh_l, pp)
            x, m = win * net - spent, ref * net - spent
        else:
            fee = (FEE * sh_l * np.minimum(pp, 1 - pp)).sum(1)
            x, m = win * sh - spent - fee, ref * sh - spent - fee
        fin = np.isfinite(m)
        np.add.at(per, ev["rid"][e], x); np.add.at(pm, ev["rid"][e][fin], m[fin]); np.add.at(usd_r, ev["rid"][e], spent)
        usd += spent.sum(); pn += x.sum(); mk_t += m[fin].sum(); mku += spent[fin].sum()
    return dict(usd=usd, mk=mk_t, mku=mku, pnl=pn, per=per, pm=pm, usd_r=usd_r)


def sec_cache():
    """整段的每秒价格和波动率特征（只算一次）。"""
    s0, psec, _ = load_seconds()
    feat, _ = vol_features(psec)
    return s0, psec, feat


def day_samples(d, par_file, sec):
    """一天的训练样本：(X, flip(X), Y, feats, 前几列是基础输入)。没有可用轮次返回 None。"""
    ev = model_events.build(force=True, src=d, par_file=par_file, sec_cache=sec)
    try:
        (Path(d) / "events.npz").unlink()          # 事件表每天几十 MB，不留
    except OSError:
        pass
    if int(ev["n_rounds"]) < 1 or len(ev["T"]) == 0:
        return None
    z = np.load(Path(d) / "book.npz")
    bk = Book({k: z[k] for k in ("ap", "bp", "a_s", "b_s")})
    ft = make_features(ev, bk, 100)
    feats = ft["feats"] + extra_features(ev, src=d)
    X = np.column_stack([f[1] for f in feats])
    sel = np.isfinite(X).all(1) & np.isfinite(ft["Y"]) & ft["still"]
    allc = list(range(X.shape[1]))
    return X[sel], flip(X[sel], allc, feats), ft["Y"][sel], feats, len(ft["feats"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", required=True, help="训练日 起:止（含），如 2026-11-01:2026-11-27")
    ap.add_argument("--out", default=str(FROZEN), help="冻结目录")
    ap.add_argument("--jobs", type=int, default=8, help="LightGBM 线程数")
    a = ap.parse_args()
    lo, hi = a.days.split(":")
    par_file = MR / "abs_params.npz"
    if not par_file.exists():
        sys.exit(f"缺 {par_file}：先运行 python src/fit_pricing.py")
    sec = sec_cache()
    Xs, Xfs, Ys, used, feats, n0 = [], [], [], [], None, None
    for day in (x.strftime("%Y-%m-%d") for x in pd.date_range(lo, hi)):
        d = LONG / f"date={day}"
        if not (d / "rounds.parquet").exists():
            print(f"{day}: 没有数据，跳过", flush=True)
            continue
        r = day_samples(d, par_file, sec)
        if r is None:
            print(f"{day}: 没有可用的轮次", flush=True)
            continue
        X, Xf, Y, f_, n0 = r
        if feats is not None:
            assert [x[0] for x in f_] == [x[0] for x in feats]
        feats = f_
        Xs.append(X); Xfs.append(Xf); Ys.append(Y); used.append(day)
        print(f"{day}: {len(Y):,} 个样本", flush=True)
    if not used:
        sys.exit("没有训练样本")
    X, Xf, Y = np.concatenate(Xs), np.concatenate(Xfs), np.concatenate(Ys)
    par = dict(GBM); par["n_jobs"] = a.jobs
    g = lgb.LGBMRegressor(**par).fit(np.r_[X, Xf], np.r_[Y, -Y]).booster_
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g.save_model(str(out / "m10_lgbm.txt"))
    names, rules = [f_[0] for f_ in feats], [str(f_[2]) for f_ in feats]
    json.dump({"D_ms": 100, "names": names[:n0], "flip": rules[:n0], "gbm": par},
              open(out / "features.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"D_ms": 100, "names": names, "flip": rules, "n_base": n0, "perp_lag_ms": 0, "perp_cap_usd": PERP_CAP,
               "spot_sample_ms": 100, "rows": int(len(Y)), "gbm": par,
               "note": "预测 = (g(x) − g(flip(x)))/2；只用顺向旧报价 50ms 后还在的样本"},
              open(out / "features_m10.json", "w"), ensure_ascii=False, indent=1)
    shutil.copy(par_file, out / "abs_params.npz")
    json.dump(used, open(out / "train_days.json", "w"))
    print(f"已冻结到 {out}：{len(used)} 天，{len(Y):,} 个样本 × {X.shape[1]} 个输入", flush=True)


if __name__ == "__main__":
    main()
