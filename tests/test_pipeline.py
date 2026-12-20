"""End-to-end test on synthetic data: fit pricing → train and freeze M10 → replay → report, then check the real-time model
against the offline pipeline. Takes about a minute.

合成数据上的端到端测试：拟合定价参数 → 训练并冻结 M10 → 重放 → 汇总，再核对实时版和离线版是否一致。约 1 分钟。
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def run(args, env):
    r = subprocess.run([sys.executable, *map(str, args)], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, f"{args}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    e = dict(os.environ, BTC5M_DATA=str(data), MIN_FRAMES="2000")
    run([ROOT / "tests" / "make_synthetic.py", data], e)
    return e, data


def test_end_to_end(env):
    e, data = env
    long_days = sorted((data / "processed" / "long").glob("date=*"))
    out = run([SRC / "fit_pricing.py", "--until", "2026-11-02"], e)
    assert (data / "processed" / "model_research" / "abs_params.npz").exists(), out
    out = run([SRC / "train_m10.py", "--days", "2026-11-02:2026-11-03", "--jobs", "2"], e)
    frozen = data / "processed" / "model_research" / "frozen"
    for f in ("m10_lgbm.txt", "features.json", "features_m10.json", "abs_params.npz", "train_days.json"):
        assert (frozen / f).exists(), out
    out = run([SRC / "replay_long.py", "run", *long_days, "--workers", "1"], e)
    assert len(list((data / "processed" / "model_research" / "long_rounds").glob("*.parquet"))) == 3, out
    out = run([SRC / "replay_long.py", "report", "--minframes", "2000"], e)
    assert "到达延迟 210 毫秒" in out and "1 个日历日" in out       # 训练用的两天默认剔除
    out = run([SRC / "check_live_vs_offline.py", long_days[-1], "3"], e)
    m = re.search(r"M10 预测的差：最大 ([0-9.]+) 美分", out)
    assert m and float(m.group(1)) < 0.5, out
    assert "方向一致 100.000%" in out or "方向一致 99.9" in out, out
