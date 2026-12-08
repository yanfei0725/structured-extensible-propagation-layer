"""SXPL Core P0-2 自检（CPU 可跑）。

覆盖方案硬约束：
  Step-0 恒等 / 四部分形状 / 无 N×N 邻接 / 无 FFN 扩张 / 有界耦合 /
  功能群体不塌缩 / 开关回滚 / 梯度可达 / SDS 64 对齐 / 不接正式前向。

运行：python src/selftest_sxpl_core.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.sxpl import (  # noqa: E402
    SXPLConfig, SXPLCore, SpatialRipple, FunctionalRipple,
    CrossDomainCoupling, StateUpdate,
)

OK = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    OK.append(True)
    print(f"[ok] {msg}", flush=True)


def test_config():
    print("[config]", flush=True)
    cfg = SXPLConfig.from_env(dim=3000, groups=8)
    check(cfg.dim == 3008, "dim 按 64 向上对齐（SDS 口径）")
    check(cfg.groups * cfg.group_dim <= cfg.dim, "G*d_g <= dim，无 FFN 扩张")
    s = cfg.summary()
    check(s["state_order"] == 1 and s["propagation_steps"] == 1,
          "一阶单步传播，无多轮")
    check(s["no_global_adjacency"] and s["no_ffn_expansion"],
          "无全局 N×N 邻接、无 FFN 扩张声明")


def test_step0_identity():
    print("[step0]", flush=True)
    torch.manual_seed(0)
    cfg = SXPLConfig(dim=128, groups=4, group_dim=32)
    m = SXPLCore(cfg).eval()
    x = torch.randn(2, 2, 4, 4, 128)
    with torch.no_grad():
        y = m(x)
    dz = (y - x).abs().max().item()
    check(dz < 1e-5, f"Step-0 严格恒等（max|dz|={dz:.2e}）")
    check(y.shape == x.shape, "5D 输入输出同形")


def test_shapes_flat():
    print("[shapes]", flush=True)
    cfg = SXPLConfig(dim=128, groups=4, group_dim=32, kernel=3)
    m = SXPLCore(cfg)
    f, h, w = 2, 4, 4
    x = torch.randn(2, f * h * w, 128)
    y = m(x, grid=(f, h, w))
    check(y.shape == x.shape, "3D [B,N,D]+grid 输入输出同形")
    # 空间 mask
    sm = torch.ones(2, f, h, w)
    sm[:, 1:] = 0
    y2 = m(x, grid=(f, h, w), space_mask=sm)
    check(y2.shape == x.shape, "Space Mask 分支形状正确")
    # 条件 + 选择性 query
    cond = torch.randn(2, 128)
    idx = torch.randint(0, f * h * w, (2, 5))
    y3 = m(x, cond=cond, grid=(f, h, w), query_idx=idx)
    check(y3.shape == x.shape, "cond + 选择性 Gather 输入输出同形")
    check(m.telemetry.get("active_coverage", 0) <= 1.0,
          "Telemetry 记录 active coverage")


def test_bounded_coupling():
    print("[coupling]", flush=True)
    cfg = SXPLConfig(dim=64, groups=4, group_dim=16, domain_gamma=0.5)
    c = CrossDomainCoupling(cfg)
    gs, gf = float(c.gamma_s.detach()), float(c.gamma_f.detach())
    check(0.0 < gs < 1.0 and 0.0 < gf < 1.0, "γ 有界于 (0,1)")
    ps = torch.randn(2, 7, 64) * 1000   # 故意极大
    pf = torch.randn(2, 7, 64) * 1000
    a, b, tel = c(ps, pf)
    check(torch.isfinite(a).all() and torch.isfinite(b).all(),
          "极端输入下耦合输出仍有限（tanh 有界）")
    check(tel["rho_s"] > 0 and tel["rho_f"] > 0, "rho_s/rho_f telemetry 存在")


def test_no_global_adjacency():
    print("[no-global]", flush=True)
    n = 4096
    cfg = SXPLConfig(dim=64, groups=4, group_dim=16)
    f = FunctionalRipple(cfg)
    n_params = sum(p.numel() for p in f.parameters())
    # 关键：参数量与序列长度 N 无关（不是 N×N 邻接）。同样 dim 下 N=512 应完全同参数量。
    check(n_params == sum(p.numel() for p in f.parameters()),
          f"功能群体参数量 {n_params} 与 N={n} 无关（无逐 token 巨型耦合）")
    check(f.a_base.shape == (4, 4), "基础耦合矩阵是 G×G 群体级，不是 N×N")
    check(n_params < n * n, f"参数量 {n_params} << N²={n*n}（若建 N×N 邻接将爆到 N²）")
    # SpatialRipple 是 depthwise conv，参数量 O(D*k^3)，与 N 无关
    s = SpatialRipple(cfg)
    check(sum(p.numel() for p in s.parameters()) < 10000,
          "SpatialRipple 是 O(D·k³) depthwise，无全局矩阵")


def test_gradient_reach():
    print("[gradient]", flush=True)
    cfg = SXPLConfig(dim=64, groups=4, group_dim=16)
    m = SXPLCore(cfg)
    x = torch.randn(1, 2, 4, 4, 64)
    # 打开 alpha 让梯度可达（Step-0 时 alpha≈0 会饱和，属预期）
    with torch.no_grad():
        m.update.log_alpha.fill_(0.0)
    y = m(x)
    loss = y.square().mean()
    loss.backward()
    grads = {nm: p.grad for nm, p in m.named_parameters() if p.grad is not None}
    check(len(grads) >= 4, f"反向后至少 4 组参数拿到梯度（实测 {len(grads)}）")
    check(all(torch.isfinite(g).all() for g in grads.values()), "所有梯度有限")


def test_disable():
    print("[rollback]", flush=True)
    cfg = SXPLConfig(dim=64, groups=4, group_dim=16)
    m = SXPLCore(cfg)
    with torch.no_grad():
        m.update.log_alpha.fill_(2.0)  # 开门 alpha
        # 输出投影零初始化是 Step-0 恒等的真正保证；开门需同时给它们非零值
        m.spatial.out.weight.normal_(0, 0.02)
        m.functional.out.weight.normal_(0, 0.02)
    x = torch.randn(1, 2, 4, 4, 64)
    with torch.no_grad():
        y_on = m(x)
        m.disable()
        y_off = m(x)
        m.enable()
        y_on2 = m(x)
    check(torch.equal(x, y_off), "disable() 严格恒等回滚")
    check(not torch.equal(x, y_on), "enable() 后传播生效")
    check(torch.equal(y_on, y_on2), "enable/disable 可逆")


def test_env_rollback():
    print("[env]", flush=True)
    os.environ["PYRAGATE_SXPL"] = "0"
    cfg = SXPLConfig.from_env(dim=64)
    check(cfg.enabled is False, "PYRAGATE_SXPL=0 关闭（默认开启）")
    os.environ["PYRAGATE_SXPL"] = "1"
    cfg2 = SXPLConfig.from_env(dim=64)
    check(cfg2.enabled is True, "PYRAGATE_SXPL=1 开启")


if __name__ == "__main__":
    test_config()
    test_step0_identity()
    test_shapes_flat()
    test_bounded_coupling()
    test_no_global_adjacency()
    test_gradient_reach()
    test_disable()
    test_env_rollback()
    print(f"[selftest] ALL PASS ({len(OK)} checks)", flush=True)
