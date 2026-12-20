"""Replay the frozen M10 model with the final entry rule, day by day, and print a summary report.

长样本重放：把冻结的 M10 模型和最终出手规则按天重放到很多天的数据上，逐轮记账，再按时段汇总。

每天一个目录（data/processed/long/date=YYYY-MM-DD/，build_long.py 生成）：book.npz、binance.npz、rounds.parquet、gaps.npy、
spot_book.npz、perp_book.npz、perp_trades.npz。冻结模型在 data/processed/model_research/frozen/（train_m10.py 生成）。

出手规则和 strategy.py 一致：
  基础规则这 1 秒的合理价变化 |Δf0| ≥ F_SIG（3 美分）、剩余 ≥ F_TAU（20 秒）、M10 方向和币安这 1 秒方向一致，
  每一档按“价格 + 手续费 + 边际 ≤ 模型价”吃（IOC 限价，等于价格上限）。
记的账（每轮一行）：到达延迟 × 边际 × 成交口径（原 = 到达前最后一本盘口上的量；保守 = 到达后下一本上还在的量）。
冻结模型的训练日写在 frozen/train_days.json，report 默认剔除这些天。

用法：
  python src/replay_long.py run    data/processed/long/date=*        逐天重放（--new 只跑新的），结果存 model_research/long_rounds/
  python src/replay_long.py report [--split 2026-11-20]              汇总（可按日期分段）
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import model_events  # noqa: E402
from features import Book, flip, make_features  # noqa: E402
from model_data import MR  # noqa: E402
from model_events import LAT  # noqa: E402
from strategy import BAD_STRIKE, F_SIG, F_TAU  # noqa: E402
from train_m10 import extra_features, pnl  # noqa: E402

FROZEN = MR / "frozen"
OUT = MR / "long_rounds"               # 每天一个 parquet
LATS = (165, 210, 290)                 # 到达延迟（毫秒）：报告默认看 210
MGS = (3.0, 4.0, 5.0)                  # 边际（美分）：最终规则用 4
NEED = ("book.npz", "binance.npz", "rounds.parquet", "spot_book.npz", "perp_book.npz", "perp_trades.npz")
_SEC = None


def sec_cache():
    """整段的每秒价格和波动率特征，每个进程只算一次。"""
    global _SEC
    if _SEC is None:
        from model_data import load_seconds, vol_features
        s0, psec, _ = load_seconds()
        feat, _ = vol_features(psec)
        _SEC = (s0, psec, feat)
    return _SEC


def load_frozen():
    g = lgb.Booster(model_file=str(FROZEN / "m10_lgbm.txt"))
    names = json.load(open(FROZEN / "features_m10.json"))["names"]
    return g, names


def run_chunk(dst, name, g10, names10):
    ev = model_events.build(force=True, src=dst, par_file=FROZEN / "abs_params.npz", sec_cache=sec_cache())
    try:
        (dst / "events.npz").unlink()          # 事件表每天几十 MB，不留
    except OSError:
        pass
    n, nR = len(ev["T"]), int(ev["n_rounds"])
    if nR < 1 or n == 0:
        return None
    z = np.load(dst / "book.npz")
    b = {k: z[k] for k in ("mid", "ex", "ap", "bp", "a_s", "b_s")}
    bk = Book(b)
    ft = make_features(ev, bk, 100)
    Xg, feats, mv, midA, d0 = ft["Xg"], ft["feats"], ft["mv"], ft["midA"], ft["d0"]
    ex = extra_features(ev, src=dst)
    feats10 = feats + ex
    if [f_[0] for f_ in feats10] != names10:
        raise RuntimeError("特征列和冻结模型的 features_m10.json 对不上")
    X10 = np.column_stack([Xg] + [f_[1] for f_ in ex])
    ok10 = np.isfinite(X10).all(1)
    yh = np.full(n, np.nan)
    if ok10.any():
        cols = list(range(X10.shape[1]))
        yh[ok10] = (g10.predict(X10[ok10]) - g10.predict(flip(X10[ok10], cols, feats10))) / 2
    V = np.clip(midA + yh, .005, .995)                       # 模型价（Up 的概率）
    dr = np.where(np.sign(yh) == mv, mv, 0)                  # 方向要和币安这 1 秒的方向一致
    val = np.isfinite(midA) & np.isfinite(yh) & (np.abs(d0) >= F_SIG) & (ev["tau"] >= F_TAU)
    # 结算异常的轮次：官方开 / 收盘价和币安价差超过 BAD_STRIKE，或开盘 = 收盘，或和上一轮开盘相同（官方价格源卡住）
    rd = pd.read_parquet(dst / "rounds.parquet").sort_values("t0")
    rd["prev_start"] = rd.start_price.shift(1)
    rd = rd.set_index("t0").reindex(ev["round_t0"])
    bn = np.load(dst / "binance.npz")
    pa = lambda t: bn["p"][np.clip(np.searchsorted(bn["T"], t, "left") - 1, 0, None)]      # noqa: E731
    t0ms = ev["round_t0"].astype(np.int64) * 1000
    sp, ep = rd.start_price.to_numpy(), rd.end_price.to_numpy()
    anom = ((np.abs(pa(t0ms) - sp) > BAD_STRIKE) | (np.abs(pa(t0ms + 300_000) - ep) > BAD_STRIKE)
            | (sp == ep) | (sp == rd.prev_start.to_numpy()))
    allm = np.ones(n, bool)
    rows = []
    for l in LATS:
        for mg in MGS:
            for cons in (False, True):
                a = pnl(ev, bk, b, V, dr, val, LAT.index(l), mg, allm, cons)
                rows.append(pd.DataFrame({"chunk": name, "t0": ev["round_t0"], "L": l, "mg": mg, "cons": cons,
                                          "mk": a["pm"], "pnl": a["per"], "usd": a["usd_r"], "anom": anom,
                                          "nbook": ev["round_nbook"]}))
    return pd.concat(rows, ignore_index=True)


def _one(d):
    d = Path(d)
    name = d.name.replace("date=", "")
    missing = [f for f in NEED if not (d / f).exists()]
    if missing:
        return name, f"缺 {', '.join(missing)}，跳过"
    try:
        g10, names10 = load_frozen()
        r = run_chunk(d, name, g10, names10)
    except Exception as e:  # noqa: BLE001
        return name, f"失败 {e!r}"
    if r is None:
        return name, "没有可用的轮次"
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_parquet(OUT / f"{name}.parquet")
    x = r[(r.L == 210) & (r.mg == 4.0) & ~r.cons]
    return name, f"{x.t0.nunique()} 轮，210ms 4c 买入 ${x.usd.sum():,.0f}，盯市 ${x.mk.sum():+,.0f}，结算 ${x.pnl.sum():+,.0f}"


def cmd_run(a):
    from concurrent.futures import ProcessPoolExecutor
    dirs = [d for d in a.dirs if not str(d).endswith(".part") and Path(d).is_dir()]
    if a.new:
        dirs = [d for d in dirs if not (OUT / f"{Path(d).name.replace('date=', '')}.parquet").exists()]
    mf = Path(dirs[0]).parent / "manifest.jsonl" if dirs else None
    if mf is not None and mf.exists():               # 只跑清单里写明建完的日子
        done = {json.loads(l)["date"] for l in open(mf) if l.strip()}
        dirs = [d for d in dirs if Path(d).name.replace("date=", "") in done]
    print(f"要跑 {len(dirs)} 天", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for name, msg in ex.map(_one, dirs):
            print(f"{name}: {msg}", flush=True)


def tstat(v):
    v = np.asarray(v, float)
    return v.sum() / (v.std(ddof=1) * np.sqrt(len(v))) if len(v) > 2 and v.std() > 0 else np.nan


def cmd_report(a):
    files = sorted(OUT.glob("*.parquet"))
    if not files:
        print(f"{OUT} 里还没有结果，先跑 run")
        return
    r = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    r["day"] = pd.to_datetime(r.t0, unit="s").dt.strftime("%Y-%m-%d")
    r = r[(r.nbook >= a.minframes)]                  # 只留盘口帧数够的轮次
    tf = FROZEN / "train_days.json"
    if not a.insample and tf.exists():               # 冻结模型的训练日不算样本外
        r = r[~r.day.isin(json.load(open(tf)))]
    cuts = [None] + list(a.split or []) + [None]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        x = r[(r.day >= (lo or "0")) & (r.day < (hi or "9"))]
        if x.empty:
            continue
        nr, nd = x.t0.nunique(), x.day.nunique()
        print(f"\n===== {lo or '起'} 到 {hi or '止'}：{nd} 个日历日，{nr:,} 轮 ≈ {nr * 300 / 86400:.1f} 天的轮次 =====")
        an = x.drop_duplicates("t0").anom
        print(f"结算异常的轮次：{int(an.sum())} 轮，占 {an.mean():.2%}（最后一列剔除这些轮次）")
        print("每格：买入 $/天；盯市收益率，盯市 $/天（按轮 t / 按日 t）；结算收益率，结算 $/天（按轮 t / 按日 t）；【剔除异常后的结算 $/天】")
        for l in LATS:
            print(f" 到达延迟 {l} 毫秒")
            for cons in (False, True):
                for mg in MGS:
                    y = x[(x.L == l) & (x.mg == mg) & (x.cons == cons)]
                    if y.empty:
                        continue
                    d_ = y.t0.nunique() * 300 / 86400
                    bd_mk, bd_p = y.groupby("day").mk.sum(), y.groupby("day").pnl.sum()
                    u_ = max(y.usd.sum(), 1e-9)
                    yc = y[~y.anom]
                    dc_ = max(yc.t0.nunique() * 300 / 86400, 1e-9)
                    print(f"  {'保守' if cons else '原　'} {mg:.0f}c ${y.usd.sum() / d_:>9,.0f}；"
                          f"{y.mk.sum() / u_:+5.1%} {y.mk.sum() / d_:>+8,.0f}（{tstat(y.mk):+5.1f} / {tstat(bd_mk):+5.1f}）；"
                          f"{y.pnl.sum() / u_:+5.1%} {y.pnl.sum() / d_:>+8,.0f}（{tstat(y.pnl):+5.1f} / {tstat(bd_p):+5.1f}）"
                          f"【{yc.pnl.sum() / dc_:>+8,.0f}】")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--new", action="store_true", help="只跑还没有结果的日子")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("report")
    p.add_argument("--split", nargs="*", help="按这些日期分段汇总")
    p.add_argument("--insample", action="store_true", help="把冻结模型的训练日也算进去")
    p.add_argument("--minframes", type=int, default=4000, help="一轮至少多少帧盘口才算（默认 4000，约 50 毫秒一帧）")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
