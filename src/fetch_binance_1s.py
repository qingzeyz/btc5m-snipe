"""Download Binance BTCUSDT 1-second klines (public data.binance.vision archive) into processed/binance_1s/.

下载币安现货 BTCUSDT 每秒 K 线（data.binance.vision 公开归档，不需要 key），校验 SHA-256，
每天存一个 parquet：index = UNIX 秒（int64），一列 close（这一秒的最后成交价，没成交的秒沿用上一秒）。
fit_pricing.py 用它拟合定价参数，train_m10.py / replay_long.py 用它算每秒波动率。

用法：python src/fetch_binance_1s.py --days 2026-09-01:2026-11-30 [--force]
"""
import argparse
import hashlib
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from model_data import PROC  # noqa: E402

BASE = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/"
OUT = PROC / "binance_1s"


def get(url, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def fetch_day(day):
    name = f"BTCUSDT-1s-{day}.zip"
    blob = get(BASE + name)
    if blob is None:
        return None, "还没发布"
    ck = get(BASE + name + ".CHECKSUM")
    if ck is not None and ck.split()[0].decode() != hashlib.sha256(blob).hexdigest():
        raise RuntimeError(f"{name} 校验不对")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4], names=["t", "close"])
    raw = raw[pd.to_numeric(raw.t, errors="coerce").notna()]        # 个别文件带表头
    t = raw.t.to_numpy(np.int64)
    sec = t // 1_000_000 if t[0] > 1e14 else t // 1000              # 2025 年起的文件是微秒
    s = pd.Series(raw.close.to_numpy(float), index=sec)
    s = s[~s.index.duplicated(keep="last")]
    d0 = int(pd.Timestamp(day, tz="UTC").timestamp())
    s = s.reindex(np.arange(d0, d0 + 86400)).ffill().bfill()
    return s.to_frame("close"), f"{int(np.isin(np.arange(d0, d0 + 86400), sec).sum())} 秒有成交"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", required=True, help="起:止（含），如 2026-09-01:2026-11-30")
    ap.add_argument("--force", action="store_true", help="已有的也重新下载")
    a = ap.parse_args()
    lo, hi = a.days.split(":")
    OUT.mkdir(parents=True, exist_ok=True)
    for d in pd.date_range(lo, hi):
        day = d.strftime("%Y-%m-%d")
        f = OUT / f"{day}.parquet"
        if f.exists() and not a.force:
            continue
        df, msg = fetch_day(day)
        if df is not None:
            df.to_parquet(f)
        print(day, msg, flush=True)


if __name__ == "__main__":
    main()
