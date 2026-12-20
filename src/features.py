"""Event features for M10's first 34 inputs (Predict book + Binance spot), the Up/Down flip, and candidate orders for replay.

M10 前 34 个输入（Predict 盘口 + 币安现货）的离线算法、Up / Down 翻面，以及重放时列出会下的单。实时版在 snipe_model.py，两边逐项一致。

每个决策时刻 T（币安现货变价）：
  - 各时间段的合理价增量（HAR + 经验分布）、盘口自己最近的变化、模型与盘口的水平差、微观价格偏离、盘口状态、币安主动买卖量；
  - 目标 Y = 10 秒后 Up 的中间价 − 锚点（D 毫秒前）中间价；
  - still = 顺向那一边的旧报价 50 毫秒后还在（M10 只用这些样本训练：能成交的只有这些）。
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model_events import BOOK_D, LAGS, LAT  # noqa: E402

D = 100          # 盘口锚点：决策时手里最新的盘口按多少毫秒前的算（公共推送通常比交易所时间戳晚几十毫秒）
FEE, Q = 0.02, 100.0      # 手续费率；重放时每单最多多少美元
L_REAL = 165     # Predict 对吃单有 150 毫秒的延迟（期间不能撤单，挂单方撤单不延迟），加上网络约在决策后 165 毫秒到达
GBM = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=400, subsample=0.5,
           subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, verbose=-1, n_jobs=8)       # 事先定死，不在测试段上调


class Book:
    def __init__(self, b):
        self.ap, self.bp, self.a_s, self.b_s = b["ap"], b["bp"], b["a_s"], b["b_s"]

    def top(self, j):
        jj = np.clip(j, 0, None)
        a, bb = self.ap[jj, 0] / 100.0, self.bp[jj, 0] / 100.0
        ok = (j >= 0) & (a > 0) & (bb > 0)
        return np.where(ok, a, np.nan), np.where(ok, bb, np.nan), self.a_s[jj, 0], self.b_s[jj, 0]

    def mid(self, j):
        a, bb, _, _ = self.top(j)
        return (a + bb) / 2


def candidates(ev, bk, V, direction, valid, li, margin, mask):
    """列出会下的单：每个方向一组 (事件下标, 各档价格, 各档数量, 哪些档够格)。同一本盘口同方向只留第一单。"""
    j = ev["jL"][:, li]
    base = valid & (j >= 0) & mask
    for side in (1, -1):
        sel = np.flatnonzero(base & (direction == side))
        if len(sel) == 0:
            continue
        js = j[sel]
        if side == 1:
            p, s, f = bk.ap[js] / 100.0, bk.a_s[js], V[sel]
        else:
            bpj = bk.bp[js] / 100.0
            p, s, f = np.where(bpj > 0, 1 - bpj, 0), bk.b_s[js], 1 - V[sel]
        q = (p > 0) & (p + FEE * np.minimum(p, 1 - p) + margin / 100 <= f[:, None] + 1e-12)
        idx = np.flatnonzero(q[:, 0])
        _, first = np.unique(js[idx], return_index=True)
        idx = idx[first]
        yield side, sel[idx], p[idx], s[idx], q[idx]


def make_features(ev, bk, D):
    """决策时刻能知道的全部输入。返回字典：Xg（全部特征）、names、feats（名字, 值, 翻面规则, 分组）、nlin（前 nlin 列给线性模型）、
    以及锚点中间价 midA、1 秒前中间价 mid1s、10 秒后中间价 mid10、目标 Y、原模型这 1 秒的变化 d0、币安这 1 秒的方向 mv、
    顺向旧报价 50 毫秒后是否还在 still。"""
    kD, L1000 = BOOK_D.index(D), LAGS.index(1000)
    mid_at = {d: bk.mid(ev["jD"][:, i]) for i, d in enumerate(BOOK_D)}
    midA, mid1s = mid_at[D], mid_at[1000]
    aA, bA, asA, bsA = bk.top(ev["jD"][:, kD])
    mid10 = bk.mid(ev["jH"][:, 0])
    d0 = ev["f0"] - ev["f0_lag"][:, L1000]
    fe_l = np.column_stack([ev["fe"], ev["fe_lag"]])
    inc = fe_l[:, :-1] - fe_l[:, 1:]                                       # 各时间段的合理价增量：[0–50], [50–100], …, [10–30 s]
    inc_names = [f"Δ合理价 {a}–{b_}ms" for a, b_ in zip([0] + LAGS[:-1], LAGS)]
    ds = [d for d in BOOK_D if d >= D]
    bchg = np.column_stack([mid_at[a] - mid_at[b_] for a, b_ in zip(ds[:-1], ds[1:])])
    bchg_names = [f"盘口已动 {a}–{b_}ms 前" for a, b_ in zip(ds[:-1], ds[1:])]
    lvl = (ev["fe_lag"][:, LAGS.index(D)] if D in LAGS else ev["fe"]) - midA
    micro = (aA * bsA + bA * asA) / np.maximum(bsA + asA, 1e-9) - midA
    momadj = ev["fm"] - ev["fe"]
    sd = np.sqrt(ev["v_har"] * ev["tau"])
    z = np.log(ev["px"] / ev["K"]) / sd
    flow = [ev[f"sflow{w}"] / np.maximum(ev[f"vol{w}"], 1e-9) for w in (100, 1000, 5000)]
    # 每个特征：(名字, 值, 翻面规则, 分组)。翻面规则：-1 取负；1 不变；"1-p"；"swap:x" 与 x 互换
    feats = ([(nm, inc[:, i], -1, "合理价增量") for i, nm in enumerate(inc_names)]
             + [(nm, bchg[:, i], -1, "盘口变化") for i, nm in enumerate(bchg_names)]
             + [("模型−盘口 水平差", lvl, -1, "水平差"), ("微观价格−中间价", micro, -1, "盘口状态"), ("动量调整", momadj, -1, "合理价增量"),
                ("τ", ev["tau"], 1, "状态"), ("锚点中间价", midA, "1-p", "状态"), ("价差", aA - bA, 1, "盘口状态"),
                ("ln卖一量", np.log1p(asA), "swap:ln买一量", "盘口状态"), ("ln买一量", np.log1p(bsA), "swap:ln卖一量", "盘口状态"),
                ("盘口失衡", (bsA - asA) / np.maximum(bsA + asA, 1e-9), -1, "盘口状态"), ("z", z, -1, "状态"), ("ln方差", np.log(ev["v_har"]), 1, "状态"),
                ("币安净买比100ms", flow[0], -1, "币安买卖量"), ("净买比1s", flow[1], -1, "币安买卖量"), ("净买比5s", flow[2], -1, "币安买卖量"),
                ("ln笔数1s", np.log1p(ev["ntr1000"]), 1, "币安买卖量"), ("ln成交量1s", np.log1p(ev["vol1000"]), 1, "币安买卖量"),
                ("Δf0 1s", d0, -1, "合理价增量"), ("Δfm 1s", ev["fm"] - ev["fm_lag"][:, L1000], -1, "合理价增量"),
                ("模型−盘口(现在)", ev["fe"] - midA, -1, "水平差")])
    mv = np.sign(ev["fe"] - ev["fe_lag"][:, L1000])

    def still_at(l):
        a_, b_, _, _ = bk.top(ev["jL"][:, LAT.index(l)])
        return np.where(mv > 0, a_ <= aA + 1e-9, np.where(mv < 0, b_ >= bA - 1e-9, False))
    return dict(Xg=np.column_stack([f[1] for f in feats]), names=[f[0] for f in feats], feats=feats,
                nlin=len(inc_names) + len(bchg_names) + 3, midA=midA, mid1s=mid1s, mid10=mid10, Y=mid10 - midA, d0=d0, mv=mv,
                still=still_at(50), still_real=still_at(L_REAL))


def flip(X_, cols_, feats):
    """Up / Down 对称：把样本翻一面（价格 p → 1−p，变化取负，买卖量互换），训练时数据翻倍、预测时取两面的平均。"""
    F = X_.copy()
    pos = {feats[c][0]: i for i, c in enumerate(cols_)}
    for i, c in enumerate(cols_):
        rule = feats[c][2]
        if rule == -1:
            F[:, i] = -X_[:, i]
        elif rule == "1-p":
            F[:, i] = 1 - X_[:, i]
        elif isinstance(rule, str) and rule.startswith("swap:"):
            F[:, i] = X_[:, pos[rule[5:]]]
    return F


def tstat(v):
    return v.sum() / (v.std(ddof=1) * math.sqrt(len(v))) if v.std() > 0 else np.nan
