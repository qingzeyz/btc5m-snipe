"""Fit the absolute pricing parameters (abs_params.npz): HAR variance forecast + empirical return distribution + short-term momentum.

拟合定价参数 abs_params.npz：HAR 波动率 + 收益率经验分布 + 短期动量。事件表（model_events.py）和实时模型都用它算合理价。

思路：先预测“剩余 τ 秒的收益率 R”的分布，再算 P(Up) = P(R ≥ −x)，x = ln(现价/开盘价)。
  1) 方差 v̂（每秒）：多个时间尺度的已实现方差取对数做线性组合，加 τ 和一天内的时段，按 R 的高斯对数似然（QLIKE）拟合。
  2) 分布形状：标准化收益率 u = R/√(v̂τ) 的经验分布，按 τ 分桶（自带厚尾和价格不动时 0 处的质量）。
  3) 条件均值：短期动量带来的预期延续 m̂，P = 1 − F((−x − m̂)/√(v̂τ))；τ ≥ 20 和 τ < 20 分开拟合。
只用 --until 之前的数据拟合，拟合段不要和之后训练 M10、重放检验的日子重叠。
数据：processed/binance_1s/（fetch_binance_1s.py）。
用法：python src/fit_pricing.py --until 2026-11-01
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).parent))
from model_data import PROC, build  # noqa: E402

OUT = PROC / "model_research"
TAU_BINS = [0, 10, 20, 40, 80, 150, 300]
MOM_K = (1, 5, 15, 30, 60, 300)
HAR_COLS = ["rv60", "rv300", "rv900", "rv3600", "rv14400", "rv86400", "ew120", "bv900",
            "rv5s_300", "rv5s_900", "rv15s_900", "rv30s_3600", "rv60s_14400", "rv60s_86400"]


def fit_har(X, R, tau, l2=1e-4):
    """log v̂ = Xβ；最小化 R 的高斯负对数似然（等价于对 R² 做 QLIKE 回归）。"""
    def f(b):
        lv = X @ b
        e = R * R / (tau * np.exp(lv))
        val = 0.5 * np.mean(lv + e) + l2 * np.sum(b[1:] ** 2)
        g = 0.5 * (X.T @ (1 - e)) / len(R) + 2 * l2 * np.r_[0, b[1:]]
        return val, g
    b0 = np.zeros(X.shape[1]); b0[0] = np.log(np.mean(R * R / tau))
    return optimize.minimize(f, b0, jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


def har_design(df, cols, mu=None):
    V = df[cols].to_numpy().copy()
    ref = df["rv30s_3600"].to_numpy()[:, None]
    V = np.where(np.isnan(V), ref, V)              # 长窗口还没攒够数据时用 1 小时的代替
    L = np.log(np.maximum(V, 0.02 * ref))          # 短窗口偶尔为 0（价格没动），设个下限免得对数发散
    if mu is None:
        mu = L.mean(axis=0)
    L = L - mu
    lt = np.log(df.tau.to_numpy() / 100.0)
    h = df.hour.to_numpy() + ((df.t0.to_numpy() % 3600) + df.s.to_numpy()) / 3600.0
    seas = np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                            np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)])
    # 整点前后 2 分钟（资金费、数据公布常在整点）
    m = ((df.t0.to_numpy() + df.s.to_numpy()) % 3600)
    top = ((m < 120) | (m > 3540)).astype(float)
    X = np.column_stack([np.ones(len(df)), L, lt, lt * lt, seas, top])
    return X, mu


class Shape:
    """标准化收益率 u 的分布，按 τ 分桶：正态（标准差尺度）、正态（稳健尺度，用 16%–84% 分位）、经验分布。
    t 分布试过：短 τ 时有一大块 u = 0（价格没动），拟合出的自由度退化到 0.1–0.2，反而变差，所以不用参数化的厚尾分布，
    直接用经验分布（它自带厚尾和 0 处的质量）。"""

    def __init__(self, u, tau):
        self.par = {}
        b = np.digitize(tau, TAU_BINS[1:-1])
        for k in range(len(TAU_BINS) - 1):
            v = u[b == k]
            v = np.sort(v[np.isfinite(v)])
            sc = np.sqrt(np.mean(v * v))
            rb = (np.quantile(v, 0.8413) - np.quantile(v, 0.1587)) / 2
            self.par[k] = (sc, rb, stats.kurtosis(v), v[:: max(1, len(v) // 100_000)])

    def cdf(self, u, tau, kind):
        out = np.empty(len(u))
        b = np.digitize(tau, TAU_BINS[1:-1])
        for k, (sc, rb, _, q) in self.par.items():
            m = b == k
            if kind == "norm":
                out[m] = ndtr(u[m] / sc)
            elif kind == "rob":
                out[m] = ndtr(u[m] / rb)
            else:   # 经验分布，P(U < u)
                out[m] = np.searchsorted(q, u[m], "left") / len(q)
        return out


def fit_shape(R, tau, v, Z, mom):
    """拟合分布形状（和动量系数）。返回 (Shape, {"τ≥20": 系数, "τ<20": 系数})。"""
    sd = np.sqrt(v * tau)
    m = np.zeros(len(R)); coefs = {}
    if mom:
        w = 1 / (v * tau)
        for nm, sel in (("τ≥20", tau >= 20), ("τ<20", tau < 20)):    # 延续要十几秒走完，τ 很短时走不完，分开拟合
            coef, *_ = np.linalg.lstsq(Z[sel] * np.sqrt(w[sel])[:, None], R[sel] * np.sqrt(w[sel]), rcond=None)
            m[sel] = Z[sel] @ coef; coefs[nm] = coef
    return Shape((R - m) / sd, tau), coefs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", required=True, help="只用这一天（UTC，不含）之前的数据拟合，如 2026-11-28")
    ap.add_argument("--rebuild", action="store_true", help="重建每轮抽样表的缓存")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = build(force=a.rebuild)
    need = ["rv900", "rv3600", "rv30s_3600", "rv60s_14400", "sig_usd900", "mom300"]
    df = df[df[need].notna().all(axis=1) & (df.sig_usd900 > 0)]
    pre = df.date < a.until
    df = df[pre].reset_index(drop=True)
    if df.empty:
        sys.exit("拟合段没有数据")
    R, tau = df.R.to_numpy(), df.tau.to_numpy()
    print(f"拟合 {df.date.min()} – {df.date.max()}：{len(df):,} 行 / {df.t0.nunique():,} 轮", flush=True)
    X, mu = har_design(df, HAR_COLS)
    b = fit_har(X, R, tau)
    v = np.exp(X @ b)
    names = ["const"] + HAR_COLS + ["ln(τ/100)", "ln²", "sin24", "cos24", "sin12", "cos12", "整点"]
    print("HAR 系数：" + ", ".join(f"{n} {c:+.3f}" for n, c in zip(names, b)))
    Z = np.nan_to_num(np.column_stack([df[f"mom{k}"].to_numpy() for k in MOM_K]))
    sh_m, mom = fit_shape(R, tau, v, Z, True)
    sh0, _ = fit_shape(R, tau, v, Z, False)
    print("动量系数：" + "；".join(f"{nm}: " + ", ".join(f"{k}s {c:+.3f}" for k, c in zip(MOM_K, co)) for nm, co in mom.items()))
    qs = np.linspace(0, 1, 4001)
    np.savez(OUT / "abs_params.npz", har_b=b, har_mu=mu, har_cols=np.array(HAR_COLS),
             mom_long=mom["τ≥20"], mom_short=mom["τ<20"], tau_bins=np.array(TAU_BINS), q_grid=qs,
             u_q=np.array([np.quantile(p[3], qs) for p in sh0.par.values()]),          # 不带动量的标准化收益率分位数
             u_q_mom=np.array([np.quantile(p[3], qs) for p in sh_m.par.values()]),     # 带动量的
             rob=np.array([p[1] for p in sh0.par.values()]),
             fit_days=np.array(sorted(df.date.unique())))
    print(f"已存 {OUT / 'abs_params.npz'}")


if __name__ == "__main__":
    main()
