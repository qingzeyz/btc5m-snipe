"""Build one directory per UTC day from purchased history (Predict book snapshots + Binance spot / perp).

长样本按天打包：Predict 盘口快照（Telonex book_snapshot_full）+ 币安现货/永续（CryptoHFTData 逐笔和 100 ms 快照）
→ 每个 UTC 日一个目录，供 fit_pricing / train_m10 / replay_long 使用。

输出  data/processed/long/date=YYYY-MM-DD/
  book.npz         mid 市场 id、ex = Predict 服务器毫秒（Telonex timestamp_us//1000）、r = ex、r_tlx = Telonex 收到毫秒、
                   ap/bp int16 美分 (n,8)、a_s/b_s float32；asks 升序、bids 降序、不足补 0；只有 Up 盘（book_snapshot_full 每帧一行）。
                   按 (mid, ex) 排序。收录交易窗口与当天 ±60 s 重叠的轮次，每轮只保留 ex ∈ [t0−360 s, t0+360 s]。
  binance.npz      现货逐笔成交按连续相同 (T, 方向, 价格) 合并的 aggTrade 近似：E, T, r=E, p, q, sell(=is_buyer_maker), f, l, n
  binance_raw.npz  现货逐笔：E, T, r=E, p, q, sell, id      （都含当天 ±60 s）
  rounds.parquet   t0、market_id、slug、start_price、end_price、resolution、price_source、resolution_source、chd_mid_t0、anomaly、anomaly_reason
  gaps.npy         (k,2) 毫秒不可信时段；gaps_detail.parquet 带原因
  spot_book.npz    E, r=E, bid, ask, bq, aq, u, flag（100 ms 快照）
  perp_book.npz    T, r=T, E, bid, ask, bq, aq, u, flag
  perp_trades.npz  T, r=T, E, p, q, sell, id（只含 MARKET）
  manifest.jsonl   每天一行统计

输入（都在 BTC5M_DATA，默认 <仓库根>/data）：
  raw/telonex/predict_fun_markets.parquet、raw/telonex/predict_fun/book_snapshot_full/   Telonex 下载的 Predict 盘口
  raw/cryptohft/、processed/hist/                                                       币安现货/永续历史
  raw/fills/date=*/rounds.parquet                                                       官方每轮开盘/收盘价和结果（slug、market_id、start_price、end_price、resolution）
market_id：映射不到的轮次用 −t0（负数，秒）作为替代 id。
用法: python src/build_long.py [--days 2026-11-30:2026-10-19] [--loop]
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BTC5M_DATA", ROOT / "data"))
OUT = DATA / "processed" / "long"
TLX = DATA / "raw/telonex/predict_fun/book_snapshot_full"
TLX_MISSING = DATA / "raw/telonex/missing.jsonl"   # 可选：供应商确认缺失的 (slug, date)
HIST = DATA / "processed/hist"
RAWC = DATA / "raw/cryptohft"
SYM = "BTCUSDT"
SER = "btc-updown-5m"
LV = 8
DAY_MS = 86_400_000
PAD = 60_000


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ 参考表
def official_rounds():
    rows = []
    for f in sorted(glob.glob(str(DATA / "raw/fills/date=*/rounds.parquet"))) + sorted(glob.glob(str(DATA / f"raw/other/{SER}/date=*/rounds.parquet"))):
        r = pd.read_parquet(f, columns=["slug", "market_id", "start_price", "end_price", "resolution"])
        rows.append(r.assign(src="fills"))
    o = pd.concat(rows, ignore_index=True)
    o = o[o.slug.str.startswith(SER + "-")]
    o["t0"] = o.slug.str.rsplit("-", n=1).str[1].astype(int)
    o = o.dropna(subset=["start_price"]).drop_duplicates("t0", keep="first").set_index("t0").sort_index()
    return o


def telonex_meta():
    m = pd.read_parquet(DATA / "raw/telonex/predict_fun_markets.parquet",
                        columns=["slug", "result_id", "status", "book_snapshot_full_from", "book_snapshot_full_to"])
    m = m[m.slug.str.startswith(SER + "-")].copy()
    m["t0"] = m.slug.str.rsplit("-", n=1).str[1].astype(int)
    return m.set_index("t0").sort_index()


def tlx_missing():
    s = set()
    if TLX_MISSING.exists():
        for l in open(TLX_MISSING):
            x = json.loads(l)
            if x.get("ch") == "book_snapshot_full":
                s.add((x["slug"], x["date"]))
    return s


# ------------------------------------------------------------------ CHD
def chd_bbo(kind, date):
    """某天的 BBO（回补的日文件 + 早先 hist 大文件里的部分），按 E 排序、按 u 去重。"""
    parts = []
    f = HIST / f"{kind}_bbo" / SYM / f"{date}.parquet"
    if f.exists():
        parts.append(pq.read_table(f).to_pandas())
    big = HIST / f"{kind}_bbo.parquet"
    d0 = int(pd.Timestamp(date, tz="UTC").timestamp() * 1000)
    if SYM == "BTCUSDT" and big.exists() and d0 + DAY_MS > 1795816799000:            # hist 大文件覆盖 2026-11-27 22:00 起
        t = pq.read_table(big, filters=[("E", ">=", d0 - PAD), ("E", "<", d0 + DAY_MS + PAD)]).to_pandas()
        parts.append(t)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True).drop_duplicates("u").sort_values(["E", "u"], kind="stable")
    return d


def chd_ready(date):
    f = HIST / "spot_bbo" / SYM / f"{date}.parquet"
    g = HIST / "perp_bbo" / SYM / f"{date}.parquet"
    if SYM == "BTCUSDT" and date >= "2026-11-28":
        return True
    return f.exists() and g.exists()


def chd_trades(ex, d0):
    parts = []
    for h in range(-1, 25):
        t = dt.datetime.fromtimestamp(d0 / 1000, dt.timezone.utc) + dt.timedelta(hours=h)
        p = RAWC / ex / t.strftime("%Y-%m-%d") / f"{t.hour:02d}" / f"{SYM}_trades.parquet"
        if p.exists():
            parts.append(pq.read_table(p, columns=["event_time", "trade_time", "trade_id", "price", "quantity",
                                                   "is_buyer_maker", "order_type"]))
    if not parts:
        return None
    t = pa.concat_tables(parts)
    df = pd.DataFrame({"E": t.column("event_time").to_numpy(), "T": t.column("trade_time").to_numpy(),
                       "id": t.column("trade_id").to_numpy(),
                       "p": pc.cast(t.column("price"), pa.float64()).to_numpy(),
                       "q": pc.cast(t.column("quantity"), pa.float64()).to_numpy(),
                       "sell": t.column("is_buyer_maker").to_numpy(zero_copy_only=False),
                       "otype": t.column("order_type").to_numpy(zero_copy_only=False)})
    df = df[(df["T"] >= d0 - PAD) & (df["T"] < d0 + DAY_MS + PAD)].drop_duplicates("id").sort_values(["T", "id"], kind="stable")
    return df


def missing_hours(date):
    out = []
    f = ROOT / "logs/chd_backfill_missing.jsonl"
    if f.exists():
        for l in open(f):
            x = json.loads(l)
            if x.get("symbol") == SYM and x["date"] == date:
                out.append(x)
    return out


# ------------------------------------------------------------------ Telonex 盘口
def top_levels(col, n):
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if arr.null_count:
        arr = pc.fill_null(arr, pa.scalar([], arr.type))
    offs = arr.offsets.to_numpy()
    vals = arr.values
    price = pc.cast(vals.field("price"), pa.float64()).to_numpy(zero_copy_only=False)
    size = pc.cast(vals.field("size"), pa.float64()).to_numpy(zero_copy_only=False)
    P = np.zeros((n, LV), np.int16)
    S = np.zeros((n, LV), np.float32)
    lens = np.diff(offs)
    start = offs[:-1]
    offcent = 0
    for k in range(LV):
        m = lens > k
        idx = start[m] + k
        c = price[idx] * 100
        rc = np.rint(c)
        offcent += int((np.abs(c - rc) > 1e-6).sum())
        P[m, k] = rc.astype(np.int16)
        S[m, k] = size[idx]
    return P, S, offcent


def load_market(path, mid, t0):
    t = pq.read_table(path, columns=["timestamp_us", "local_timestamp_us", "bids", "asks"])
    ex = t.column("timestamp_us").to_numpy() // 1000
    keep = (ex >= (t0 - 360) * 1000) & (ex <= (t0 + 360) * 1000)
    t = t.filter(pa.array(keep))
    n = t.num_rows
    if n == 0:
        return None, 0
    bp, b_s, o1 = top_levels(t.column("bids"), n)
    ap, a_s, o2 = top_levels(t.column("asks"), n)
    ex = t.column("timestamp_us").to_numpy() // 1000
    return dict(mid=np.full(n, mid, np.int64), ex=ex.astype(np.int64), r=ex.astype(np.int64),
                r_tlx=(t.column("local_timestamp_us").to_numpy() // 1000).astype(np.int64),
                ap=ap, a_s=a_s, bp=bp, b_s=b_s), o1 + o2


# ------------------------------------------------------------------ 一天
def build_day(date, off, meta, tmiss):
    d0 = int(pd.Timestamp(date, tz="UTC").timestamp() * 1000)
    t0s = [t for t in meta.index if (d0 - 360_000) <= t * 1000 < d0 + DAY_MS + PAD]
    # 准备情况
    need, files = [], {}
    for t0 in t0s:
        slug = f"{SER}-{t0}"
        r = meta.loc[t0]
        if not r.book_snapshot_full_from:
            continue
        days = sorted({dt.datetime.fromtimestamp(t0, dt.timezone.utc).strftime("%Y-%m-%d"),
                       dt.datetime.fromtimestamp(t0 + 299, dt.timezone.utc).strftime("%Y-%m-%d")})
        fs = [TLX / dd / f"{slug}.parquet" for dd in days]
        for dd, f in zip(days, fs):
            # 只有当天开始的轮次必须齐；前后 ±60 s 重叠进来的邻日轮次缺了不阻塞（缺的帧记入 gaps）
            if not f.exists() and (slug, dd) not in tmiss and d0 <= t0 * 1000 < d0 + DAY_MS:
                need.append(slug)
        files[t0] = [f for f in fs if f.exists()]
    if need:
        return None, f"Telonex 未齐 {len(need)}"
    if not chd_ready(date):
        return None, "CHD 未齐"
    tmp = OUT / f"date={date}.part"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    stats = {"date": date}
    gaps = []
    # --- 盘口
    parts, offcent, no_frames = [], 0, []
    for t0, fs in files.items():
        mid = int(off.market_id.get(t0, -t0)) if t0 in off.index else -t0
        got = []
        for f in fs:
            p, oc = load_market(f, mid, t0)
            offcent += oc
            if p is not None:
                got.append(p)
        if got:
            parts.append({k: np.concatenate([g[k] for g in got]) for k in got[0]})
        # 交易窗口内的帧
        exs = np.concatenate([g["ex"] for g in got]) if got else np.array([], np.int64)
        win = np.sort(exs[(exs >= t0 * 1000) & (exs < (t0 + 300) * 1000)])
        if (d0 - PAD) <= t0 * 1000 < d0 + DAY_MS:
            if len(win) == 0:
                no_frames.append(t0)
                gaps.append((t0 * 1000, (t0 + 300) * 1000, "telonex_no_frames"))
            else:
                e = np.r_[t0 * 1000, win, (t0 + 300) * 1000]
                for i in np.flatnonzero(np.diff(e) > 60_000):
                    gaps.append((int(e[i]), int(e[i + 1]), "telonex_frame_gap_60s"))
    for t0 in t0s:
        if t0 not in files and (d0 <= t0 * 1000 < d0 + DAY_MS):
            gaps.append((t0 * 1000, (t0 + 300) * 1000, "telonex_no_metadata"))
    if parts:
        book = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        o = np.lexsort((book["ex"], book["mid"]))
        book = {k: v[o] for k, v in book.items()}
        np.savez(tmp / "book.npz", **book)
        stats["book_frames"] = int(len(book["ex"]))
        stats["book_markets"] = int(len(np.unique(book["mid"])))
        stats["book_mid_fallback"] = int(len(np.unique(book["mid"][book["mid"] < 0])))
    stats["book_offcent_levels"] = offcent
    stats["rounds_no_frames"] = len(no_frames)
    # --- CHD 现货 BBO
    sp = chd_bbo("spot", date)
    for nb in (-1, 1):                                      # 前后一天的 ±60 s
        dd = (pd.Timestamp(date) + pd.Timedelta(days=nb)).strftime("%Y-%m-%d")
        x = chd_bbo("spot", dd) if (HIST / "spot_bbo" / SYM / f"{dd}.parquet").exists() else None
        if x is not None:
            sp = pd.concat([sp, x], ignore_index=True) if sp is not None else x
    sp = sp[(sp.E >= d0 - PAD) & (sp.E < d0 + DAY_MS + PAD)].drop_duplicates("u").sort_values(["E", "u"], kind="stable")
    np.savez(tmp / "spot_book.npz", E=sp.E.values, r=sp.E.values, bid=sp.bid.values, ask=sp.ask.values,
             bq=sp.bq.values, aq=sp.aq.values, u=sp.u.values, flag=sp.flag.values)
    pp = chd_bbo("perp", date)
    for nb in (-1, 1):
        dd = (pd.Timestamp(date) + pd.Timedelta(days=nb)).strftime("%Y-%m-%d")
        x = chd_bbo("perp", dd) if (HIST / "perp_bbo" / SYM / f"{dd}.parquet").exists() else None
        if x is not None:
            pp = pd.concat([pp, x], ignore_index=True) if pp is not None else x
    pp = pp[(pp.E >= d0 - PAD) & (pp.E < d0 + DAY_MS + PAD)].drop_duplicates("u").copy()
    pp.loc[pp["T"] < 0, "T"] = pp.loc[pp["T"] < 0, "E"]       # 整点合成快照没有撮合时间，用 E
    pp = pp.sort_values(["T", "u"], kind="stable")
    np.savez(tmp / "perp_book.npz", T=pp["T"].values, r=pp["T"].values, E=pp.E.values, bid=pp.bid.values,
             ask=pp.ask.values, bq=pp.bq.values, aq=pp.aq.values, u=pp.u.values, flag=pp.flag.values)
    stats["spot_book"] = int(len(sp)); stats["perp_book"] = int(len(pp))
    for name, d in (("spot", sp), ("perp", pp)):
        stats[f"{name}_gap_msgs"] = int(((d.flag.values & 2) > 0).sum())
        d = d.sort_values(["E", "u"], kind="stable")
        e = d.E.values
        big = np.flatnonzero(np.diff(e) > 5000)
        for i in big:
            gaps.append((int(e[i]), int(e[i + 1]), f"chd_{name}_no_msgs_5s"))
        for i in np.flatnonzero((d.flag.values & 2) > 0):
            gaps.append((int(e[max(i - 1, 0)]), int(e[i]), f"chd_{name}_seq_gap"))
        if len(e):
            if e[0] > d0 - PAD + 5000:
                gaps.append((d0 - PAD, int(e[0]), f"chd_{name}_start"))
            if e[-1] < d0 + DAY_MS + PAD - 5000:
                gaps.append((int(e[-1]), d0 + DAY_MS + PAD, f"chd_{name}_end"))
    for x in missing_hours(date):
        h0 = d0 + x["hh"] * 3_600_000
        gaps.append((h0, h0 + 3_600_000, f"chd_missing_{x['ex']}_{x['kind']}"))
    # --- 成交
    st = chd_trades("binance_spot", d0)
    np.savez(tmp / "binance_raw.npz", E=st.E.values, T=st["T"].values, r=st.E.values, p=st.p.values, q=st.q.values,
             sell=st.sell.values.astype(bool), id=st.id.values)
    T, s_, p_ = st["T"].values, st.sell.values.astype(bool), st.p.values
    new = np.r_[True, (T[1:] != T[:-1]) | (s_[1:] != s_[:-1]) | (p_[1:] != p_[:-1])]
    g = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:] - 1, len(T) - 1]
    q = np.bincount(g, weights=st.q.values)
    np.savez(tmp / "binance.npz", E=st.E.values[first], T=T[first], r=st.E.values[first], p=p_[first], q=q,
             sell=s_[first], f=st.id.values[first], l=st.id.values[last], n=(last - first + 1))
    stats["spot_trades"] = int(len(st)); stats["spot_aggtrades"] = int(len(first))
    pt = chd_trades("binance_futures", d0)
    pt = pt[pt.otype == "MARKET"]
    np.savez(tmp / "perp_trades.npz", T=pt["T"].values, r=pt["T"].values, E=pt.E.values, p=pt.p.values,
             q=pt.q.values, sell=pt.sell.values.astype(bool), id=pt.id.values)
    stats["perp_trades"] = int(len(pt))
    # --- 轮次
    day_t0 = [t for t in meta.index if d0 <= t * 1000 < d0 + DAY_MS]
    spE, spm = sp.E.values, ((sp.bid + sp.ask) / 2).values

    def chd_mid(ms):
        i = np.searchsorted(spE, ms, side="right") - 1
        return float(spm[i]) if i >= 0 and ms - spE[i] < 5000 else np.nan

    rows = []
    for t0 in day_t0:
        m = meta.loc[t0]
        cm0, cm1 = chd_mid(t0 * 1000), chd_mid((t0 + 300) * 1000)
        if t0 in off.index:
            o = off.loc[t0]
            row = dict(t0=t0, market_id=int(o.market_id), start_price=float(o.start_price), end_price=float(o.end_price),
                       resolution=o.resolution, price_source="official_" + o.src, resolution_source="official_" + o.src)
        else:
            rid = str(m.result_id) if m.result_id is not None else ""
            res = {"0": "Up", "1": "Down"}.get(rid)
            row = dict(t0=t0, market_id=-t0, start_price=cm0, end_price=cm1,
                       resolution=res if res else ("Up" if cm1 >= cm0 else "Down"),
                       price_source="chd_mid", resolution_source="telonex_result_id" if res else "chd_mid")
        row["slug"] = f"{SER}-{t0}"
        row["chd_mid_t0"] = cm0
        prev = off.start_price.get(t0 - 300, np.nan) if (t0 - 300) in off.index else np.nan
        reasons = []
        if row["price_source"].startswith("official"):
            if np.isfinite(cm0) and abs(row["start_price"] - cm0) > 1:
                reasons.append("start_vs_chd_gt_1usd")
            if row["start_price"] == row["end_price"]:
                reasons.append("start_eq_end")
            if np.isfinite(prev) and row["start_price"] == prev:
                reasons.append("start_eq_prev_start")
        row["anomaly"] = bool(reasons)
        row["anomaly_reason"] = ",".join(reasons)
        rows.append(row)
    rd = pd.DataFrame(rows)
    rd.to_parquet(tmp / "rounds.parquet", index=False)
    stats["rounds"] = int(len(rd))
    stats["rounds_official"] = int(rd.price_source.str.startswith("official").sum())
    stats["rounds_anomaly"] = int(rd.anomaly.sum())
    # --- gaps
    gd = pd.DataFrame(gaps, columns=["start_ms", "end_ms", "reason"]).sort_values("start_ms") if gaps else \
        pd.DataFrame({"start_ms": pd.Series([], dtype="int64"), "end_ms": pd.Series([], dtype="int64"), "reason": pd.Series([], dtype="str")})
    gd.to_parquet(tmp / "gaps_detail.parquet", index=False)
    np.save(tmp / "gaps.npy", gd[["start_ms", "end_ms"]].to_numpy(np.int64).reshape(-1, 2))
    stats["gaps"] = int(len(gd))
    stats["gap_reasons"] = gd.reason.value_counts().to_dict() if len(gd) else {}
    stats["mb"] = round(sum(f.stat().st_size for f in tmp.iterdir()) / 1e6, 1)
    final = OUT / f"date={date}"
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    with open(OUT / "manifest.jsonl", "a") as f:
        f.write(json.dumps(stats) + "\n")
    return stats, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default="2026-11-30:2026-10-19")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--force", action="store_true", help="已建的天也重建（成功后才替换旧目录）")
    ap.add_argument("--out", default=None, help="输出目录，默认 data/processed/long")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    hi, lo = a.days.split(":")
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(lo, hi)[::-1]]
    OUT.mkdir(parents=True, exist_ok=True)
    meta = telonex_meta()
    while True:
        off = official_rounds()
        tmiss = tlx_missing()
        todo = [d for d in days if a.force or not (OUT / f"date={d}" / "rounds.parquet").exists()]
        if not todo:
            log("全部完成")
            return
        built = 0
        for d in todo:
            t = time.time()
            try:
                s, why = build_day(d, off, meta, tmiss)
            except Exception as e:  # noqa: BLE001
                log(d, "失败", repr(e)[:300])
                continue
            if s:
                built += 1
                log(d, f"{time.time()-t:.0f}s", {k: s[k] for k in ("book_frames", "book_markets", "book_mid_fallback", "rounds",
                                                                    "rounds_official", "rounds_anomaly", "rounds_no_frames",
                                                                    "spot_book", "perp_book", "spot_trades", "gaps", "mb") if k in s})
        if not a.loop:
            return
        if not built:
            time.sleep(300)


if __name__ == "__main__":
    main()
