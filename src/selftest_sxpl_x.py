"""SXPL-X 自检：P0 执行体系 + P1 SSM/MatrixFree 的正确性与隔离。"""
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from sxpl_x import (  # noqa: E402
    SXPLXConfig, SeparableStencil, X3DRuntime, IOAwareCoupling,
    SelectiveTemporalSSM, associative_scan, MatrixFreePropagation, SXPLXCore)
from cache_identity import CacheKey  # noqa: E402

OK = []
def check(c, msg):
    OK.append(bool(c))
    print(("  [ok] " if c else "  [FAIL] ") + msg)

print("=== SXPL-X selftest ===")
cfg = SXPLXConfig(dim=128, grid=(4, 8, 8), ss_rank=16, cheb_order=3)

# 1. SeparableStencil 算术 27→9 + Step-0 恒等增量
st = SeparableStencil(cfg)
check(st.n_add == 9 and st.n_mul_orig == 27,
      f"Separable 算术 {st.n_mul_orig}→{st.n_add}（27→9）")
x5 = torch.randn(1, 4, 8, 8, 128)
y = st(x5)
check(y.shape == x5.shape, "Separable 输出同形 [B,F,H,W,D]")
check(float(st.out.weight.detach().abs().max()) == 0.0, "Separable 输出门零起步（Step-0 恒等）")

# 1b. 融合路径：单次 3D conv 与三次 1D conv 数学等价；默认开，env 可回滚
check(st.fused, "Separable 融合默认开启（单次 3D conv）")
with torch.no_grad():
    st.out.weight.normal_(0, 0.02)
st_old = SeparableStencil(cfg)
st_old.load_state_dict(st.state_dict())
st_old.fused = False
_err = (st(x5) - st_old(x5)).abs().max().item()
check(_err < 1e-4, f"融合单次 conv ≡ 三次 1D conv（max err={_err:.2e}）")
_old_fused = os.environ.get("PYRAGATE_SXPL_X_FUSED")
try:
    os.environ["PYRAGATE_SXPL_X_FUSED"] = "0"
    st_roll = SeparableStencil(cfg)
    check(not st_roll.fused, "PYRAGATE_SXPL_X_FUSED=0 回滚到三次独立 conv")
finally:
    if _old_fused is None:
        os.environ.pop("PYRAGATE_SXPL_X_FUSED", None)
    else:
        os.environ["PYRAGATE_SXPL_X_FUSED"] = _old_fused

# 2. associative_scan 正确性：对比串行递推
B, F, R = 2, 8, 4
a = torch.rand(B, F, R) * 0.5
b = torch.randn(B, F, R)
x0 = torch.randn(B, R)
h_par = associative_scan(a, b, x0)
h_ser = torch.zeros_like(h_par)
prev = x0.clone()
for t in range(F):
    prev = a[:, t] * prev + b[:, t]
    h_ser[:, t] = prev
err = float((h_par - h_ser).abs().max())
check(err < 1e-4, f"Parallel Associative Scan == 串行递推 (max err={err:.2e})")

# 3. SSM 不展平空间 + Step-0 恒等
ssm = SelectiveTemporalSSM(cfg)
ys = ssm(x5)
check(ys.shape == x5.shape, "SSM 保持 [B,F,H,W,D]（未 raster 展平）")
check(float(ssm.out.weight.abs().max()) == 0.0, "SSM 输出门零起步（Step-0 恒等）")

# 4. MatrixFree 不建 N×N + Step-0 恒等
mf = MatrixFreePropagation(cfg)
calls = {"n": 0}
def op(z):
    calls["n"] += 1
    return z
out = mf(x5, op)
check(float((out - x5).abs().max()) < 1e-6, "MatrixFree Step-0 恒等（高阶门零起步）")
check(calls["n"] == cfg.cheb_order, f"Chebyshev 递推调用 op {cfg.cheb_order} 次（无 N×N 矩阵）")

# 5. X3DRuntime 缓存身份：版本变化即失效
rt = X3DRuntime(cfg)
k1 = rt._key(step=10, sample_id="s1", sigma_bin="mid", weight_version="v1", layer_id=2)
k2 = rt._key(step=10, sample_id="s1", sigma_bin="mid", weight_version="v2", layer_id=2)
rt.put(k1, x5.clone())
check(rt.get(k1) is not None, "CacheKey 同身份命中")
check(rt.get(k2) is None, "权重版本变化 → 过期特征失效（禁复用）")
k3 = rt._key(step=11, sample_id="s1", sigma_bin="mid", weight_version="v1", layer_id=2)
check(rt.get(k3) is None, "训练步变化 → 失效")
check(rt.stats["miss"] >= 2 and rt.stats["invalid"] >= 0,
      f"版本/步变化走 cache miss（miss={rt.stats['miss']}），禁过期复用")

# 6. DoubleBuffer / Prefetch / Dependency 调度
rt.swap_buffer(x5.clone()); rt.swap_buffer(x5.clone())
check(rt.stats["double_buffer_swaps"] == 2, "DoubleBuffer 双缓冲切换")
rt.prefetch("t1", lambda: torch.zeros(1))
check(rt.stats["prefetch"] == 1, "Prefetch 预取")
plan = rt.schedule(["coupling", "spatial", "functional", "update"])
check(plan == ["spatial", "functional", "coupling", "update"],
      f"依赖调度合法顺序（非线性耦合不重排）: {plan}")

# 7. IOAwareCoupling 有界 + rho
cp = IOAwareCoupling(cfg)
ps, pf, tel = cp(torch.randn(1, 4, 8, 8, 128), torch.randn(1, 4, 8, 8, 128))
check(0 < tel["rho_s"] < 3 and 0 < tel["rho_f"] < 3,
      f"耦合 rho 有界 {tel['rho_s']:.3f}/{tel['rho_f']:.3f}")

# 8. SXPLXCore Step-0 恒等 + disable 回滚
core = SXPLXCore(cfg)
y0 = core(x5.clone(), step=1, weight_version="v1")
dz = float((y0 - x5).abs().max())
check(dz < 1e-5, f"SXPLXCore Step-0 恒等 (max|dz|={dz:.2e})")
core.disable()
check(torch.equal(core(x5.clone()), x5), "disable() 回滚：原样返回")

# 9. env 回滚
os.environ["PYRAGATE_SXPL_X"] = "0"
c2 = SXPLXCore(SXPLXConfig(dim=128, grid=(4, 8, 8)))
check(torch.equal(c2(x5.clone()), x5), "PYRAGATE_SXPL_X=0 env 回滚")
os.environ.pop("PYRAGATE_SXPL_X", None)

print(f"\n[selftest] {sum(OK)}/{len(OK)}", "ALL PASS" if all(OK) else "HAS FAIL")
sys.exit(0 if all(OK) else 1)
