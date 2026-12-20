"""Fast tests that need no data or model files: modules import, and the entry rule / fee / fill rules behave.

不需要数据和模型文件的快速测试：模块能导入；出手规则、手续费、吃单记账的规则对。
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MODULES = ["snipe_model", "strategy", "model_data", "model_events", "features", "fit_pricing", "train_m10",
           "replay_long", "build_long", "fetch_binance_1s", "check_live_vs_offline"]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


# ---------------------------------------------------------------- strategy.py
def test_fee():
    import strategy as st
    assert st.fee(0.30) == pytest.approx(0.02 * 0.30)
    assert st.fee(0.80) == pytest.approx(0.02 * 0.20)


def test_limit_ticks():
    import strategy as st
    # f = 0.60，边际 4 美分：0.55 + 0.009 + 0.04 = 0.599 ≤ 0.60，0.56 + 0.0088 + 0.04 = 0.6088 > 0.60
    assert st.limit_ticks(0.60) == 55
    assert st.limit_ticks(0.60, margin_c=3.0) == 56
    # 三位小数的市场
    assert st.limit_ticks(0.60, dp=3) == 551


def test_limit_ticks_matches_offline_rule():
    """strategy.limit_ticks 和离线记账（features.candidates）用的是同一条“价 + 手续费 + 边际 ≤ 信号价”。"""
    import features
    import strategy as st
    for f in np.linspace(0.1, 0.95, 40):
        k = st.limit_ticks(f)
        ok = lambda p: p + features.FEE * min(p, 1 - p) + st.MARGIN_C / 100 <= f + 1e-12   # noqa: E731
        assert ok(k / 100) or k == 0
        assert not ok((k + 1) / 100)


class Stub:
    """假的 SnipeModel：dfair0 / signal 返回给定的值。"""

    def __init__(self, d, s):
        self.d, self.s = d, s

    def dfair0(self, t0, K, now=None):
        return self.d

    def signal(self, market, t0, K, now=None):
        return self.s


ASKS = [[0.50, 100.0], [0.51, 100.0]]      # Up 卖盘
BIDS = [[0.47, 100.0], [0.46, 100.0]]      # Up 买盘 → Down 卖盘 0.53、0.54


def test_decide_up():
    import strategy as st
    o = st.decide(Stub((0.05, 120.0), {"v10": 0.60, "dir10": 1}), 1, 0, 90000.0, ASKS, BIDS, usd=10)
    assert o is not None and o.side == "Up"
    assert o.limit == pytest.approx(0.55)
    assert o.shares == pytest.approx(int(10 / 0.55 * 100) / 100)


def test_decide_down():
    import strategy as st
    # Down 的信号价 = 1 − 0.36 = 0.64；Down 卖一 = 1 − 0.47 = 0.53
    o = st.decide(Stub((-0.05, 120.0), {"v10": 0.36, "dir10": -1}), 1, 0, 90000.0, ASKS, BIDS, usd=10)
    assert o is not None and o.side == "Down"
    assert o.limit == pytest.approx(st.limit_ticks(0.64) / 100)


@pytest.mark.parametrize("d,s", [
    ((0.02, 120.0), {"v10": 0.70, "dir10": 1}),     # 这 1 秒变化不到 3 美分
    ((0.05, 15.0), {"v10": 0.70, "dir10": 1}),      # 剩余不到 20 秒
    ((0.05, 120.0), {"v10": 0.70, "dir10": 0}),     # 方向和币安这 1 秒不一致
    ((0.05, 120.0), {"v10": 0.54, "dir10": 1}),     # 卖一 0.50 + 0.01 + 0.04 = 0.55 > 0.54：边际不够
    ((0.05, 120.0), None),                          # 模型还没准备好
    (None, {"v10": 0.70, "dir10": 1}),
])
def test_decide_filters(d, s):
    import strategy as st
    assert st.decide(Stub(d, s), 1, 0, 90000.0, ASKS, BIDS, usd=10) is None


def test_decide_empty_book():
    import strategy as st
    assert st.decide(Stub((0.05, 120.0), {"v10": 0.70, "dir10": 1}), 1, 0, 90000.0, [], BIDS, usd=10) is None


def test_round_ok():
    import strategy as st
    assert st.round_ok(90000.0, 89950.0, 90003.0)
    assert not st.round_ok(None, 89950.0, 90003.0)
    assert not st.round_ok(90000.0, 89950.0, 90030.0)          # 和自算的差 30 美元
    assert not st.round_ok(90000.0, 90000.0, 90002.0)          # 和上一轮一模一样、又和币安差 2 美元：价格源卡住
    assert st.round_ok(90000.0, 90000.0, 90000.2)              # 一样但和币安对得上：巧合
    assert st.round_ok(90000.0, 89950.0, None, spot_now=90100.0)  # 没有自算的，用现价粗比（门槛 150）


# ---------------------------------------------------------------- 离线记账
def _ev(T, rid, n_rounds=1):
    return {"T": np.asarray(T, np.int64), "rid": np.asarray(rid, np.int64), "n_rounds": n_rounds}


def test_fill_cap_per_order():
    import train_m10 as tm
    pp = np.array([[0.40, 0.45, 0.60]])
    ss = np.array([[200.0, 200.0, 0.0]])            # 0.60 那档不够格，数量记 0
    sh, take = tm.fill_shares(_ev([0], [0]), np.array([0]), pp, ss)
    # 每单最多 Q = 100 美元：0.40 那档吃满 80 美元，0.45 那档只吃 20 美元
    assert take.sum() == pytest.approx(100.0)
    assert sh[0, 0] == pytest.approx(200.0) and sh[0, 1] == pytest.approx(20.0 / 0.45)


def test_fill_dedupe_5s():
    import train_m10 as tm
    pp = np.array([[0.40], [0.40], [0.40]])
    ss = np.array([[50.0], [50.0], [50.0]])
    # 同一轮同一价位：2 秒后那单吃不到（量已被自己吃光），6 秒后那单又能吃
    sh, _ = tm.fill_shares(_ev([0, 2000, 8000], [0, 0, 0]), np.array([0, 1, 2]), pp, ss)
    assert sh[:, 0] == pytest.approx([50.0, 0.0, 50.0])


def test_fee_in_shares():
    import train_m10 as tm
    sh = np.array([[100.0]])
    pp = np.array([[0.30]])
    assert tm.fee_shares(sh, pp)[0] == pytest.approx(100 * 0.02 * 0.30 / 0.30)


def test_tie_pays_half():
    import pandas as pd
    import model_events as me
    rounds = pd.DataFrame({"t0": [0, 300], "start_price": [1.0, 2.0], "end_price": [1.0, 3.0], "price_source": ["official", "official"]})
    ev = me.attach_payout({"win_up": np.array([True, True]), "t0": np.array([0, 300])}, rounds)
    assert ev["pay_up"].tolist() == [0.5, 1.0]
