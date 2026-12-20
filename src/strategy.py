"""The final trading rule on top of the M10 signal: when to take, which side, at what limit price and size.

最终的出手规则（M10 信号之上）：什么时候出手、买哪一边、限价和数量。只做判断，不连接口、不下单。

规则：
  1. M10 给出方向（dir10 ≠ 0，只在顺着币安这 1 秒方向的一边）。
  2. 过滤：基础规则这 1 秒的合理价变化 |dfair0| ≥ F_SIG（3 美分），且这一轮剩余 ≥ F_TAU（20 秒）。
  3. 这一边的信号价 f = v10（买 Up）或 1 − v10（买 Down）；Down 的卖盘 = 1 − Up 买盘。
  4. 卖一价 + 手续费 + 安全边际（MARGIN_C = 4 美分）≤ f 才出手。
  5. 下带保护价的 IOC 单：限价 = 满足“价 + 手续费 + 边际 ≤ f”的最高一档，限价外的档不吃；每单最多 usd 美元。
  6. 官方开盘价异常的轮次（和上一轮开盘价一模一样且和币安对不上，或和自算的开盘价差太多）整轮不出手。
手续费 = 2% × 股数 × min(价, 1 − 价)，平台从到手股数里扣。持有到结算。

用法：
    from snipe_model import SnipeModel
    from strategy import decide
    order = decide(model, market, t0, K, asks, bids, usd=10)    # asks / bids：这个市场最新的 Up 盘口 [[价, 量], …]
    if order is not None:
        ...  # 自己的下单层：买 order.side，限价 order.limit，order.shares 股，IOC
"""
from dataclasses import dataclass

FEE_RATE = 0.02            # 吃单手续费率
F_SIG = 0.03               # 门槛：基础规则这 1 秒的合理价变化（美元 / 股）
F_TAU = 20.0               # 剩余秒数下限
MARGIN_C = 4.0             # 安全边际（美分）
P_LO, P_HI = 0.02, 0.98    # 限价只在这个范围里
MIN_ORDER_USD = 1.0        # 平台最小单
BAD_STRIKE = 20.0          # 官方开盘价和自算的差超过这么多美元，这一轮不出手
STUCK_TOL = 0.5            # 官方开盘价和上一轮相同、且和币安差超过这么多美元：价格源卡住


def fee(p):
    """每股手续费（美元）。"""
    return FEE_RATE * min(p, 1 - p)


def limit_ticks(f, dp=2, margin_c=MARGIN_C):
    """满足“价 + 手续费 + 边际 ≤ f”的最高一档，按价格的整数刻度返回（dp = 价格小数位）。"""
    ticks = int(f * 10 ** dp)
    while ticks > 0 and ticks / 10 ** dp + fee(ticks / 10 ** dp) + margin_c / 100 > f + 1e-12:
        ticks -= 1
    return ticks


def best_ask(up, asks, bids):
    """买这一边能吃到的最便宜的价格和量；没有返回 None。Down 的卖盘 = 1 − Up 买盘。"""
    if up:
        return (asks[0][0], asks[0][1]) if asks else None
    return (round(1 - bids[0][0], 6), bids[0][1]) if bids else None


@dataclass
class Order:
    side: str            # "Up" / "Down"
    limit: float         # IOC 限价
    shares: float        # 股数（按限价和 usd 算的上限）
    usd: float           # 最多花多少美元
    v: float             # 这一边的信号价 f
    dfair0: float        # 基础规则这 1 秒的合理价变化
    tau: float           # 剩余秒数


def decide_from_signal(s, dfair0, tau, asks, bids, usd, dp=2, margin_c=MARGIN_C, f_sig=F_SIG, f_tau=F_TAU):
    """已经算好的 M10 信号 s（SnipeModel.signal() 的结果）→ Order 或 None。"""
    if s is None or not s.get("dir10") or dfair0 is None:
        return None
    if abs(dfair0) < f_sig or tau < f_tau:
        return None
    up = s["dir10"] > 0
    f = s["v10"] if up else 1 - s["v10"]
    top = best_ask(up, asks, bids)
    if top is None:
        return None
    p0 = top[0]
    if p0 + fee(p0) + margin_c / 100 > f + 1e-12:
        return None
    ticks = limit_ticks(f, dp, margin_c)
    limit = ticks / 10 ** dp
    if not (P_LO <= limit <= P_HI) or usd < MIN_ORDER_USD:
        return None
    shares = int(usd / limit * 100) / 100
    if shares * limit < MIN_ORDER_USD - 1e-9:
        return None
    return Order("Up" if up else "Down", limit, shares, usd, round(f, 5), round(dfair0, 5), round(tau, 3))


def decide(model, market, t0, K, asks, bids, usd, dp=2, now=None, margin_c=MARGIN_C, f_sig=F_SIG, f_tau=F_TAU):
    """现货价格变动后调用：先用 dfair0 过滤（便宜），过了才算 M10。返回 Order 或 None。"""
    d = model.dfair0(t0, K, now)
    if d is None:
        return None
    dfair0, tau = d
    if abs(dfair0) < f_sig or tau < f_tau:
        return None
    return decide_from_signal(model.signal(market, t0, K, now), dfair0, tau, asks, bids, usd, dp, margin_c, f_sig, f_tau)


def round_ok(official_start, prev_official_start, my_strike, spot_now=None):
    """这一轮能不能出手（开盘几秒后拿到官方开盘价时调用一次）。
    my_strike = 自算的开盘价（进入这一轮前最后一个现货中间价）；没有（比如刚启动）就用 spot_now 粗比，门槛放宽到 150 美元。
    官方开盘价和上一轮一模一样、又和币安对不上（> STUCK_TOL）：价格源卡住；和参考价差超过门槛：不出手。"""
    if official_start is None:
        return False
    ref = my_strike if my_strike is not None else spot_now
    if prev_official_start == official_start and (ref is None or abs(ref - official_start) > STUCK_TOL):
        return False
    lim = BAD_STRIKE if my_strike is not None else 150.0
    return ref is None or abs(ref - official_start) <= lim
