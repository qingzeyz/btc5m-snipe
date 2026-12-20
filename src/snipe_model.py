"""Real-time M10 model: feed Binance spot trades, spot book ticker, perp trades / book ticker and Predict order books,
then call signal() at a decision time to get the signal price. Computation only: no network, no orders.

M10 的实时版：逐笔喂币安现货成交、现货买一卖一、永续逐笔和买一卖一、Predict 盘口，在决策时刻给出信号价。只做计算，不连任何接口，不下单。

冻结的参数放在一个目录里（train_m10.py 生成），这里只读：
    abs_params.npz      HAR 波动率 + 经验分布 + 动量的定价参数（fit_pricing.py）
    features.json       前 34 个输入（盘口 + 币安现货）的名字、翻面规则、盘口锚点 D
    features_m10.json   全部输入的名字和翻面规则、永续封顶、现货快照间隔
    m10_lgbm.txt        LightGBM 模型

用法（都在同一个线程里调用）：
    m = SnipeModel("data/processed/model_research/frozen")
    m.seed_seconds(sec0, prices)                    # 用最近 24 小时的每秒收盘价预热（至少 20 分钟），否则要自己攒
    m.on_trade(T, p, q, is_sell)                    # 每一笔币安现货 aggTrade：T 成交毫秒、p 价、q 量、is_sell = 推送里的 m
    m.on_spot_book(t, bid, ask, bid_qty, ask_qty)   # 现货 bookTicker 每次更新（t 本机毫秒）；模块内按 100 毫秒取快照
    m.on_perp_book(t, bid, ask)                     # 永续 bookTicker（t 用推送里的 T）
    m.on_perp_trade(t, q, is_sell)                  # 永续每笔成交
    m.on_book(market, ex, asks, bids)               # 每一条 Predict 盘口推送：ex = updateTimestampMs，asks / bids = [[价, 量], …]（Up 这一边）
    d = m.dfair0(t0, K)                             # 基础规则这 1 秒的合理价变化和剩余秒数（约 2 微秒，用来先过滤）
    s = m.signal(market, t0, K)                     # 现货价格变动后调用；K = 这一轮的开盘价
    if s is not None and s["dir10"]:
        s["v10"]                                    # Up 的信号价（预计 10 秒后的 Up 中间价）
        s["dir10"]                                  # +1 只买 Up，−1 只买 Down
出手规则见 strategy.py。

signal() 返回 None 的情况：预热不够（每秒价格不足 20 分钟、逐笔不足 5 分 5 秒、这个市场的盘口不足 5 秒、
现货买一卖一和永续不足 1 秒）、剩余时间不在 3–299 秒、所需时刻的盘口缺一边报价。
"""
import bisect
import json
import math
from pathlib import Path

import numpy as np

LAGS = (50, 100, 250, 500, 1000, 2000, 5000, 10000, 30000)      # 币安价格的滞后（毫秒）
MOM_MS = (1000, 5000, 15000, 30000, 60000, 300000)              # 动量窗口（毫秒）
TRADE_KEEP = 320_000                                             # 逐笔保留多久（毫秒）
BOOK_KEEP = 7_000                                                # 每个市场的盘口保留多久（毫秒，按交易所时间）
SEC_KEEP = 86_400 + 64                                           # 每秒价格保留多少个
RESYNC = 3600                                                    # 每多少秒把滚动和重新精确算一遍（防浮点漂移）

# 每秒波动率特征：名字 → (序列, 窗口, 最少样本, 乘数)。序列：r2 = 1 秒对数收益率平方；rK = K 秒对数收益率平方；bp = 双幂项
ROLL = {
    "rv60": ("r1", 60, 20, 1.0), "rv300": ("r1", 300, 100, 1.0), "rv900": ("r1", 900, 300, 1.0),
    "rv3600": ("r1", 3600, 1200, 1.0), "rv14400": ("r1", 14400, 4800, 1.0), "rv86400": ("r1", 86400, 28800, 1.0),
    "bv900": ("bp", 900, 300, (math.pi / 2) / 5),
    "rv5s_300": ("r5", 300, 100, 1 / 5), "rv5s_900": ("r5", 900, 300, 1 / 5), "rv15s_900": ("r15", 900, 300, 1 / 15),
    "rv30s_3600": ("r30", 3600, 1200, 1 / 30), "rv60s_14400": ("r60", 14400, 4800, 1 / 60), "rv60s_86400": ("r60", 86400, 28800, 1 / 60),
}
EW_HL, EW_MIN = 120, 120
SIG_W, SIG_MIN = 900, 300


def _phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


class _Seconds:
    """每秒最后成交价和由它算出的波动率特征，增量更新。第 i 秒的特征只用到第 i 秒为止的价格。"""

    def __init__(self):
        cap = 2 * SEC_KEEP
        self.lp = np.full(cap, np.nan)      # 对数价
        self.p = np.full(cap, np.nan)       # 价
        self.n = 0                          # 已有多少秒
        self.last_sec = None                # 最后一个已入库的秒
        self.sum = {k: 0.0 for k in ROLL}
        self.cnt = {k: 0 for k in ROLL}
        self.ew_num = self.ew_den = 0.0
        self.ew_cnt = 0
        self.d_sum = self.d_sq = 0.0
        self.d_cnt = 0
        self.since_sync = 0
        self.feat = None                    # 最近一次算好的特征字典

    # 某个序列在下标 i 的值（缺数据返回 nan）
    def _x(self, series, i):
        lp = self.lp
        if series == "bp":
            if i < 10:
                return math.nan
            return abs(lp[i] - lp[i - 5]) * abs(lp[i - 5] - lp[i - 10])
        k = int(series[1:])
        if i < k:
            return math.nan
        d = lp[i] - lp[i - k]
        return d * d

    def _d(self, i):
        return self.p[i] - self.p[i - 1] if i >= 1 else math.nan

    def _exact(self):
        """按定义从数组重新算所有滚动和（启动预热和定期校准用）。"""
        n, lp, p = self.n, self.lp[:self.n], self.p[:self.n]
        ser = {}
        for k in (1, 5, 15, 30, 60):
            x = np.full(n, np.nan)
            if n > k:
                x[k:] = (lp[k:] - lp[:-k]) ** 2
            ser[f"r{k}"] = x
        bp = np.full(n, np.nan)
        if n > 10:
            a5 = np.abs(lp[5:] - lp[:-5])                 # a5[j] 对应下标 j+5
            bp[10:] = a5[5:] * a5[:-5]
        ser["bp"] = bp
        for name, (s, w, _, _) in ROLL.items():
            x = ser[s][max(0, n - w):]
            ok = np.isfinite(x)
            self.sum[name], self.cnt[name] = float(x[ok].sum()), int(ok.sum())
        d = np.diff(p[max(0, n - SIG_W - 1):])            # 最近 900 个“美元变动”
        d = d[np.isfinite(d)]
        self.d_sum, self.d_sq, self.d_cnt = float(d.sum()), float((d * d).sum()), int(len(d))
        # 指数加权：只看最近 40 个半衰期，再往前的权重可以忽略
        x = ser["r1"][max(0, n - 40 * EW_HL):]
        a = 1 - math.exp(math.log(0.5) / EW_HL)
        num = den = 0.0
        for v in x[np.isfinite(x)]:
            num = v + (1 - a) * num
            den = 1 + (1 - a) * den
        self.ew_num, self.ew_den = num, den
        self.ew_cnt = int(np.isfinite(ser["r1"]).sum())
        self.since_sync = 0

    def seed(self, sec0, prices):
        """prices[i] 是第 sec0 + i 秒的最后成交价（没成交的秒已经沿用上一价；真缺的填 nan）。"""
        pr = np.asarray(prices, float)[-SEC_KEEP:]
        sec0 = sec0 + len(prices) - len(pr)
        self.n = len(pr)
        self.p[:self.n] = pr
        self.lp[:self.n] = np.log(pr)
        self.last_sec = sec0 + self.n - 1
        self._exact()
        self._features()

    def append(self, price):
        """加入下一秒（last_sec + 1）的价格，price 可以是 nan。"""
        if self.n == len(self.lp):                        # 缓冲区满了：把最近的一段挪到前面
            keep = SEC_KEEP
            self.lp[:keep] = self.lp[self.n - keep:self.n]
            self.p[:keep] = self.p[self.n - keep:self.n]
            self.n = keep
        i = self.n
        self.p[i] = price
        self.lp[i] = math.log(price) if price == price else math.nan
        self.n += 1
        self.last_sec = (self.last_sec + 1) if self.last_sec is not None else 0
        self.since_sync += 1
        if self.since_sync >= RESYNC:
            self._exact()
        else:
            for name, (s, w, _, _) in ROLL.items():
                new, old = self._x(s, i), self._x(s, i - w) if i - w >= 0 else math.nan
                if new == new:
                    self.sum[name] += new; self.cnt[name] += 1
                if old == old:
                    self.sum[name] -= old; self.cnt[name] -= 1
            new, old = self._d(i), self._d(i - SIG_W) if i - SIG_W >= 1 else math.nan
            if new == new:
                self.d_sum += new; self.d_sq += new * new; self.d_cnt += 1
            if old == old:
                self.d_sum -= old; self.d_sq -= old * old; self.d_cnt -= 1
            r2 = self._x("r1", i)
            if r2 == r2:
                a = 1 - math.exp(math.log(0.5) / EW_HL)
                self.ew_num = r2 + (1 - a) * self.ew_num
                self.ew_den = 1 + (1 - a) * self.ew_den
                self.ew_cnt += 1
        self._features()

    def _features(self):
        f = {}
        for name, (_, _, minp, mult) in ROLL.items():
            c = self.cnt[name]
            f[name] = max(self.sum[name], 0.0) / c * mult if c >= minp else math.nan
        f["ew120"] = self.ew_num / self.ew_den if self.ew_cnt >= EW_MIN and self.ew_den > 0 else math.nan
        c = self.d_cnt
        if c >= SIG_MIN:
            var = (self.d_sq - self.d_sum * self.d_sum / c) / (c - 1)
            f["sig_usd900"] = math.sqrt(var) if var > 0 else math.nan
        else:
            f["sig_usd900"] = math.nan
        self.feat = f


class _Fair:
    """HAR 波动率 + 经验分布的合理价。P(Up) = 1 − F((−x − m)/√(v̂τ))，F 按 τ 分桶、桶之间按 ln τ 线性插值。"""

    def __init__(self, q, pg, tau_bins):
        self.q, self.pg = q, pg
        tb = tau_bins.astype(float)
        self.cent = np.log(np.sqrt(np.maximum(tb[:-1], 3) * tb[1:]))
        self._cent_l = [float(v) for v in self.cent]

    def __call__(self, x, sd, tau, m=0.0):
        u = (-x - m) / sd
        # 快路径：这一批时刻的 τ 都落在同一对桶之间（τ 随滞后递增，看首尾即可），省掉分组和掩码。数值和通用路径逐位相同。
        nc = len(self.cent)
        ka = min(max(bisect.bisect_left(self._cent_l, math.log(max(tau[0], 1e-3))), 1), nc - 1)
        kb = min(max(bisect.bisect_left(self._cent_l, math.log(max(tau[-1], 1e-3))), 1), nc - 1)
        if ka == kb:
            c0, c1 = self._cent_l[ka - 1], self._cent_l[ka]
            w = np.minimum(np.maximum((np.log(tau) - c0) / (c1 - c0), 0.0), 1.0)
            return 1 - ((1 - w) * np.interp(u, self.q[ka - 1], self.pg, left=0.0, right=1.0)
                        + w * np.interp(u, self.q[ka], self.pg, left=0.0, right=1.0))
        lt = np.log(np.clip(tau, 1e-3, None))
        k1 = np.clip(np.searchsorted(self.cent, lt), 1, len(self.cent) - 1)
        k0 = k1 - 1
        w = np.clip((lt - self.cent[k0]) / (self.cent[k1] - self.cent[k0]), 0, 1)
        c = np.empty(len(u))
        for k in np.unique(k0):
            sel = k0 == k
            c[sel] = ((1 - w[sel]) * np.interp(u[sel], self.q[k], self.pg, left=0.0, right=1.0)
                      + w[sel] * np.interp(u[sel], self.q[k + 1], self.pg, left=0.0, right=1.0))
        return 1 - c


class SnipeModel:
    def __init__(self, model_dir):
        d = Path(model_dir)
        par = np.load(d / "abs_params.npz")
        meta = json.load(open(d / "features.json", encoding="utf-8"))
        self.D = int(meta["D_ms"])
        self.names = meta["names"]
        self.hb = par["har_b"]
        self.har_cols = [str(c) for c in par["har_cols"]]
        self.har_mu = par["har_mu"]
        self.nC = len(self.har_cols)
        self.mom_long, self.mom_short = par["mom_long"], par["mom_short"]
        self.fe = _Fair(par["u_q"], par["q_grid"], par["tau_bins"])
        self.fm = _Fair(par["u_q_mom"], par["q_grid"], par["tau_bins"])
        import lightgbm as lgb
        meta10 = json.load(open(d / "features_m10.json", encoding="utf-8"))
        self.m10 = lgb.Booster(model_file=str(d / "m10_lgbm.txt"))
        self.names10 = meta10["names"]
        assert self.names10[:len(self.names)] == self.names, "features_m10.json 的前几个输入应和 features.json 相同"
        pos10 = {n: i for i, n in enumerate(self.names10)}
        self.flip10_sign = np.array([-1.0 if r == "-1" else 1.0 for r in meta10["flip"]])
        self.flip10_1mp = [i for i, r in enumerate(meta10["flip"]) if r == "1-p"]
        self.flip10_src = np.array([pos10[r[5:]] if r.startswith("swap:") else i for i, r in enumerate(meta10["flip"])])
        self.perp_lag = int(meta10.get("perp_lag_ms", 0))
        self.perp_cap = float(meta10.get("perp_cap_usd", 2.5))
        self.spot_sample_ms = int(meta10.get("spot_sample_ms", 100))
        self.sqT, self.sq = [], []                   # 现货买一卖一快照：时间、(中间价, 买一量, 卖一量, 价差)
        self._sq_last, self._sq_bucket = None, None  # 最新一次更新、它所在的 100 毫秒格
        self.pbT, self.pbM, self.pb_seen = [], [], 0  # 永续中间价（变了才记）和最近一次收到的时间
        self.ptT, self.pcS, self.pcQ = [], [], []     # 永续逐笔：时间、累计净买量、累计成交量
        self.sec = _Seconds()
        self.cur_sec = None             # 正在进行的那一秒
        self.cur_p = math.nan
        self.tT, self.tP = [], []                                # 价格序列：时间、价（成交价或中间价，看喂的是什么）
        self.fT, self.cS, self.cQ = [], [], []                   # 逐笔成交：时间、累计净买量、累计成交量
        self.T, self.p = 0, math.nan
        self.books = {}                 # 市场 → [ex 列表, (卖一, 买一, 卖一量, 买一量) 列表]
        self._lags = np.array((0,) + LAGS, float)
        self._ds = [dd for dd in (0, 60, 100, 200, 300, 500, 1000, 2000, 5000) if dd >= self.D]
        self.har_base = math.nan
        self.sig0 = math.nan

    # ------------------------------------------------------------ 喂数据
    def seed_seconds(self, sec0, prices):
        self.sec.seed(int(sec0), prices)
        self._har()

    def _har(self):
        f = self.sec.feat
        ref = f["rv30s_3600"]
        self.sig0 = f["sig_usd900"]
        if not ref == ref or ref <= 0:
            self.har_base = math.nan
            return
        v = np.array([f[c] for c in self.har_cols])
        v = np.where(np.isnan(v), ref, v)
        lg = np.log(np.maximum(v, 0.02 * ref)) - self.har_mu
        self.har_base = float(self.hb[0] + lg @ self.hb[1:1 + self.nC])

    def on_trade(self, T, p, q, is_sell):
        """一笔币安成交，价格也取自它（成交价口径）。"""
        self.on_price(T, p)
        self.on_flow(T, q, is_sell)

    def on_price(self, T, p):
        """价格更新一次（成交价或买一卖一中间价）。T 毫秒，必须不早于上一次。"""
        if self.tT and T < self.tT[-1]:
            T = self.tT[-1]
        s = T // 1000
        sc = self.sec
        if self.cur_sec is None or s > self.cur_sec:
            if self.cur_sec is not None and (sc.last_sec is None or self.cur_sec > sc.last_sec):
                if sc.last_sec is None:
                    sc.last_sec = self.cur_sec - 1
                sc.append(self.cur_p)                                   # 上一秒走完了，入库
            if sc.last_sec is not None and s - 1 > sc.last_sec:        # 中间没有更新的秒：60 秒以内沿用上一价，更长算缺失
                gap = s - 1 - sc.last_sec
                fill = sc.p[sc.n - 1] if (s - sc.last_sec) <= 60 else math.nan
                for _ in range(min(gap, SEC_KEEP)):
                    sc.append(fill)
                sc.last_sec = s - 1
            self.cur_sec = s
            if sc.feat is not None:
                self._har()
        self.cur_p = p
        self.tT.append(T); self.tP.append(p)
        self.T, self.p = T, p
        if len(self.tT) > 20000 and len(self.tT) % 4096 == 0:
            cut = bisect.bisect_left(self.tT, T - TRADE_KEEP)
            if cut > 0:
                del self.tT[:cut], self.tP[:cut]

    def on_flow(self, T, q, is_sell):
        """一笔币安现货成交的量和方向（算主动买卖量用）。"""
        if self.fT and T < self.fT[-1]:
            T = self.fT[-1]
        self.fT.append(T)
        self.cS.append((self.cS[-1] if self.cS else 0.0) + (-q if is_sell else q))
        self.cQ.append((self.cQ[-1] if self.cQ else 0.0) + q)
        if len(self.fT) > 20000 and len(self.fT) % 4096 == 0:
            cut = bisect.bisect_left(self.fT, T - 60_000) - 1
            if cut > 0:
                del self.fT[:cut], self.cS[:cut], self.cQ[:cut]

    def on_book(self, market, ex, asks, bids):
        b = self.books.get(market)
        if b is None:
            b = self.books[market] = ([], [])
            if len(self.books) > 8:                                     # 只留最近的几个市场
                for k in sorted(self.books)[:-6]:
                    del self.books[k]
        if asks and bids:
            row = (round(asks[0][0] * 100) / 100.0, round(bids[0][0] * 100) / 100.0,
                   float(np.float32(asks[0][1])), float(np.float32(bids[0][1])))
        else:
            row = None                                                  # 缺一边报价：这一本不能当锚
        b[0].append(ex); b[1].append(row)
        if len(b[0]) > 512 and b[0][0] < ex - 2 * BOOK_KEEP:
            cut = bisect.bisect_left(b[0], ex - BOOK_KEEP)
            del b[0][:cut], b[1][:cut]

    def on_spot_book(self, t, bid, ask, bq, aq):
        """现货买一卖一更新一次。按 spot_sample_ms（默认 100 毫秒）的整格取快照；设为 0 则每次更新都记。"""
        st = ((bid + ask) / 2, bq, aq, ask - bid)
        ms = self.spot_sample_ms
        if ms <= 0:
            self.sqT.append(t); self.sq.append(st)
        else:
            bkt = t // ms
            if self._sq_last is not None and bkt > self._sq_bucket:      # 过了整格：上一格末的状态就是那一格的快照
                self.sqT.append((self._sq_bucket + 1) * ms); self.sq.append(self._sq_last)
            self._sq_last, self._sq_bucket = st, bkt
        if len(self.sqT) > 4096:
            cut = bisect.bisect_left(self.sqT, t - 3000)
            del self.sqT[:cut], self.sq[:cut]

    def on_perp_book(self, t, bid, ask):
        """永续买一卖一更新一次。"""
        m = (bid + ask) / 2
        self.pb_seen = t
        if not self.pbM or m != self.pbM[-1]:
            if self.pbT and t < self.pbT[-1]:
                t = self.pbT[-1]
            self.pbT.append(t); self.pbM.append(m)
            if len(self.pbT) > 8192:
                cut = bisect.bisect_left(self.pbT, t - 3000)
                del self.pbT[:max(cut - 1, 0)], self.pbM[:max(cut - 1, 0)]     # 留一条 3 秒以前的，保证往回查得到

    def on_perp_trade(self, t, q, is_sell):
        """永续一笔成交。"""
        if self.ptT and t < self.ptT[-1]:
            t = self.ptT[-1]
        self.ptT.append(t)
        self.pcS.append((self.pcS[-1] if self.pcS else 0.0) + (-q if is_sell else q))
        self.pcQ.append((self.pcQ[-1] if self.pcQ else 0.0) + q)
        if len(self.ptT) > 30000 and len(self.ptT) % 4096 == 0:
            cut = bisect.bisect_left(self.ptT, t - 5000) - 1           # 留一条更早的，累计量的差才算得对
            if cut > 0:
                del self.ptT[:cut], self.pcS[:cut], self.pcQ[:cut]

    def _spot_asof(self, t):
        """t 时刻能用的现货快照 (时间, 状态)；没有返回 None。"""
        ms = self.spot_sample_ms
        if ms > 0 and self._sq_last is not None and t // ms > self._sq_bucket:
            return (self._sq_bucket + 1) * ms, self._sq_last              # 最新那一格的快照还没入列，但已经定了
        i = bisect.bisect_right(self.sqT, t) - 1
        return (self.sqT[i], self.sq[i]) if i >= 0 else None

    def _perp_at(self, t):
        i = bisect.bisect_right(self.pbT, t + self.perp_lag) - 1
        return self.pbM[i] if i >= 0 else math.nan

    def features10(self, market, t0, K, now=None, base=None):
        """M10 的 54 个输入：前 34 个同 features()，后面是现货买一卖一和永续。不满足条件返回 None。
        base：已经算好的 features() 结果，传进来就不重算（signal() 里这样用，省一半时间）。"""
        r = base if base is not None else self.features(market, t0, K, now)
        if r is None:
            return None
        x, midA, mv = r
        T, px = (self.T if now is None or now < self.T else int(now)), self.p
        tau = t0 + 300 - T / 1000
        sd0 = self.sig0 * math.sqrt(tau)
        z = (px - K) / sd0
        delta = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) / sd0      # 合理价对币安价（美元）的斜率
        s0 = self._spot_asof(T)
        if s0 is None or T - s0[0] >= 1000 or not self.sqT or self.sqT[0] > T - 1000:
            return None
        if not self.pbT or T + self.perp_lag - self.pb_seen >= 1000 or self.pbT[0] > T - 1000 or not self.ptT:
            return None
        mid0, bq, aq, spr = s0[1]
        out = np.empty(len(self.names10))
        n0 = len(x)
        out[:n0] = x
        k = n0
        out[k] = delta * (mid0 - px); k += 1
        for w in (100, 300, 1000):
            sw = self._spot_asof(T - w)
            out[k] = delta * (mid0 - (sw[1][0] if sw is not None else self.sq[0][0])); k += 1
        out[k] = (bq - aq) / max(bq + aq, 1e-9); k += 1
        out[k] = spr; k += 1
        p0 = self._perp_at(T)
        dper = {}
        for w in (25, 50, 100, 250, 1000):
            d = p0 - self._perp_at(T - w)
            dper[w] = d
            out[k] = delta * d; k += 1
            if w <= 100:
                out[k] = delta * min(max(d, -self.perp_cap), self.perp_cap); k += 1
        for w in (50, 250, 1000):
            out[k] = delta * (dper[w] - (px - self._price_at(T - w))); k += 1
        i1 = bisect.bisect_right(self.ptT, T)
        q1 = self.pcQ[i1 - 1] if i1 > 0 else 0.0
        s1 = self.pcS[i1 - 1] if i1 > 0 else 0.0
        for w in (100, 1000):
            i0 = bisect.bisect_right(self.ptT, T - w)
            q_0 = self.pcQ[i0 - 1] if i0 > 0 else 0.0
            s_0 = self.pcS[i0 - 1] if i0 > 0 else 0.0
            out[k] = round((s1 - s_0) / max(q1 - q_0, 1e-9), 6); k += 1        # 取 6 位小数，和训练时一致（避免浮点误差落在树的切分点上）
            if w == 1000:
                out[k] = round(math.log1p(max(q1 - q_0, 0.0)), 6); k += 1
        if not np.isfinite(out).all():
            return None
        return out, midA, mv

    # ------------------------------------------------------------ 查询
    def _price_at(self, t):
        i = bisect.bisect_right(self.tT, t) - 1
        return self.tP[i] if i >= 0 else math.nan

    def _book_at(self, b, t):
        i = bisect.bisect_right(b[0], t) - 1
        return b[1][i] if i >= 0 else None

    def _var(self, tau, tsec):
        hb, nC = self.hb, self.nC
        lt = np.log(tau / 100.0)
        h = (tsec % 86400) / 3600.0
        m = tsec % 3600
        seas = (hb[nC + 3] * np.sin(2 * np.pi * h / 24) + hb[nC + 4] * np.cos(2 * np.pi * h / 24)
                + hb[nC + 5] * np.sin(4 * np.pi * h / 24) + hb[nC + 6] * np.cos(4 * np.pi * h / 24)
                + hb[nC + 7] * ((m < 120) | (m > 3540)))
        return np.exp(self.har_base + hb[nC + 1] * lt + hb[nC + 2] * lt * lt + seas)

    def _mom(self, t, p_t, tau):
        z = np.array([math.log(p_t / self._price_at(t - w)) for w in MOM_MS])
        return float(z @ (self.mom_long if tau >= 20 else self.mom_short))

    def ready(self):
        return (self.har_base == self.har_base and self.sig0 == self.sig0 and self.sig0 > 0
                and bool(self.tT) and self.tT[0] <= self.T - 301_000
                and bool(self.fT) and self.fT[0] <= self.T - 5_000)

    def dfair0(self, t0, K, now=None):
        """基础规则这 1 秒的合理价变化（过滤条件用的那个量）和剩余秒数，约 2 微秒。还没准备好返回 None。
        只做“强信号才出手”的账本可以先调它：|dfair0| < 0.02 或剩余 < 20 秒时不必再调 signal()，省掉大部分计算。"""
        T, px = (self.T if now is None or now < self.T else int(now)), self.p
        tau = t0 + 300 - T / 1000
        if not (3 <= tau <= 299) or not self.ready():
            return None
        p1 = self._price_at(T - 1000)
        return (_phi((px - K) / (self.sig0 * math.sqrt(tau))) - _phi((p1 - K) / (self.sig0 * math.sqrt(tau + 1.0))), tau)

    def features(self, market, t0, K, now=None):
        """决策时刻的 34 个输入（顺序同 features.json），以及锚点中间价和币安这 1 秒的方向。不满足条件返回 None。
        now：决策时刻（毫秒）。不给就用最近一次价格更新的时刻；在永续或买一卖一更新时调用要传当前时刻。"""
        T, px = (self.T if now is None or now < self.T else int(now)), self.p
        tau = t0 + 300 - T / 1000
        b = self.books.get(market)
        if b is None or not (3 <= tau <= 299) or not self.ready() or T - self.T > 5000:
            return None
        rows = [self._book_at(b, T - dd) for dd in self._ds]
        if any(r is None for r in rows):
            return None
        mids = [(r[0] + r[1]) / 2 for r in rows]
        aA, bA, asA, bsA = rows[0]
        midA = mids[0]
        ts = T - self._lags
        pl = np.array([px] + [self._price_at(T - w) for w in LAGS])
        taus = tau + self._lags / 1000.0
        v = self._var(taus, ts / 1000.0)
        sd = np.sqrt(v * taus)
        x = np.log(pl) - math.log(K)
        fe = self.fe(x, sd, taus)
        i1 = 1 + LAGS.index(1000)
        m_now, m_1s = self._mom(T, px, tau), self._mom(T - 1000, pl[i1], tau + 1.0)
        fm = self.fm(x[[0, i1]], sd[[0, i1]], taus[[0, i1]], np.array([m_now, m_1s]))
        f0 = _phi((px - K) / (self.sig0 * math.sqrt(tau)))
        f0_1s = _phi((pl[i1] - K) / (self.sig0 * math.sqrt(tau + 1.0)))
        i_now = max(bisect.bisect_right(self.fT, T) - 1, 0)
        fl = []
        for w in (100, 1000, 5000):
            i_w = max(bisect.bisect_right(self.fT, T - w) - 1, 0)
            fl.append((self.cS[i_now] - self.cS[i_w], self.cQ[i_now] - self.cQ[i_w], i_now - i_w))
        iD = 1 + LAGS.index(self.D) if self.D in LAGS else 0
        out = np.empty(len(self.names))
        out[0:9] = fe[:-1] - fe[1:]
        nb = len(mids) - 1
        for i_ in range(nb):
            out[9 + i_] = mids[i_] - mids[i_ + 1]
        k = 9 + nb
        out[k] = fe[iD] - midA
        out[k + 1] = (aA * bsA + bA * asA) / max(bsA + asA, 1e-9) - midA
        out[k + 2] = fm[0] - fe[0]
        out[k + 3] = tau
        out[k + 4] = midA
        out[k + 5] = aA - bA
        out[k + 6] = math.log1p(asA)
        out[k + 7] = math.log1p(bsA)
        out[k + 8] = (bsA - asA) / max(bsA + asA, 1e-9)
        out[k + 9] = x[0] / sd[0]
        out[k + 10] = math.log(v[0])
        out[k + 11] = fl[0][0] / max(fl[0][1], 1e-9)
        out[k + 12] = fl[1][0] / max(fl[1][1], 1e-9)
        out[k + 13] = fl[2][0] / max(fl[2][1], 1e-9)
        out[k + 14] = math.log1p(fl[1][2])
        out[k + 15] = math.log1p(fl[1][1])
        out[k + 16] = f0 - f0_1s
        out[k + 17] = fm[0] - fm[1]
        out[k + 18] = fe[0] - midA
        if not np.isfinite(out).all():
            return None
        mv = float(np.sign(fe[0] - fe[i1]))
        return out, midA, mv

    def signal(self, market, t0, K, now=None):
        r = self.features(market, t0, K, now)
        if r is None:
            return None
        midA, mv = r[1], r[2]
        r10 = self.features10(market, t0, K, now, base=r)
        if r10 is None:
            return None
        x10 = r10[0]
        f10 = x10[self.flip10_src] * self.flip10_sign
        for i in self.flip10_1mp:
            f10[i] = 1 - x10[i]
        g = self.m10.predict(np.vstack([x10, f10]))
        yh = float(g[0] - g[1]) / 2                              # Up / Down 对称：两面预测取平均
        sg = (yh > 0) - (yh < 0)
        return {"midA": midA, "mv": mv, "yh10": yh, "v10": min(max(midA + yh, 0.005), 0.995),
                "dir10": int(mv) if sg == mv and mv != 0 else 0}      # 只在顺着币安这 1 秒方向的一边出手
