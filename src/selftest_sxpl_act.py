"""SXPL ACT 抗塌缩约束自检（纯 CPU，不依赖 GPU kernel）。"""
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from sxpl_act import (  # noqa: E402
    ACTConfig, SXPLACT, bounded_rho, vicreg_loss, orthogonal_loss,
    SpatialResidualConv, SparseGroupMixer, SIGReg, predictable_residual,
    view_consistency_loss, TrustRegionCoupling)

OK = []
def check(c, msg):
    OK.append(bool(c))
    print(("  [ok] " if c else "  [FAIL] ") + msg)

print("=== SXPL ACT selftest (CPU) ===")
torch.manual_seed(0)

# 第一刀：rho 硬约束 <1
rho = bounded_rho(torch.tensor([5.0, -5.0, 0.0]), 0.9)
check(bool((rho < 0.9).all()), f"rho=sigmoid(raw)*0.9 全 <0.9: {rho.tolist()}")

# 第二刀：VICReg 区分塌缩 vs 丰富
zc = torch.zeros(8, 4); zr = torch.randn(8, 4)
v1, c1 = vicreg_loss(zc); v2, c2 = vicreg_loss(zr)
check(float(v1.detach()) > float(v2.detach()),
      f"VICReg 方差罚：塌缩 {float(v1):.3f} > 丰富 {float(v2):.3f}")
check(float(c1.detach()) >= 0 and float(c2.detach()) >= 0, "协方差罚非负")

# 正交正则
check(float(orthogonal_loss(torch.ones(4, 4) * 0.25).detach()) > 0,
      "正交正则：秩1混合矩阵被罚")

# 第三刀：空间残差 + 稀疏 mixer
sc = SpatialResidualConv(16)
x = torch.randn(2, 2, 4, 4, 16)
check(float((sc(x) - x).abs().max().detach()) < 1e-6, "空间残差式 X+Conv 的 Step-0 恒等")
gmx = SparseGroupMixer(4, 4, 16)
check(float(gmx.mask.sum()) < 16, f"SparseGroupMixer 三对角 mask（{int(gmx.mask.sum())}/16）")

# 第四刀：输出 scale + LayerNorm
act = SXPLACT(ACTConfig(dim=16), groups=4, group_dim=4)
d = act.delta(torch.randn(2, 16) * 0.01)
check(float(d.abs().max().detach()) < 1.0, f"delta 幅度受控 max={float(d.abs().max()):.4f}")
check(float(act.rho().detach()) < 0.9, "总装 rho 有界")

# Trust-region coupling：近零 + warmup
tr = TrustRegionCoupling(16)
a_s, a_f = tr.alpha()
check(float(a_s.detach()) < 0.1 and float(a_f.detach()) < 0.1,
      f"coupling alpha<0.1（初始 {float(a_s):.5f}）")
check(tr.warmup_scale() < 1.0, f"coupling warmup 起步<1（{tr.warmup_scale():.3f}）")
ps, pf, tel = tr(torch.randn(2, 16), torch.randn(2, 16))
check(0 < tel["rho_s"] < 3 and 0 < tel["rho_f"] < 3,
      f"coupling rho 有界 {tel['rho_s']:.3f}/{tel['rho_f']:.3f}")

# SIGReg / 双视图 / 残差分解
sg = SIGReg(8, n_samples=8, n_ts=4)
check(torch.isfinite(sg(torch.randn(8, 4, 8))).item(), "SIGReg 输出有限")
check(float(view_consistency_loss(zr, zr).detach()) < 1e-8, "双视图一致性：同视图=0")
r = torch.randn(2, 3, 4, 4, 4)
rp, rf = predictable_residual(r, None)
check(tuple(rp.shape) == tuple(r.shape), "可预测残差分解保持形状")

# losses 组合 + disabled 回滚
losses = act.losses(torch.randn(2, 16), torch.randn(2, 16))
check(all(torch.isfinite(v).item() for v in losses.values()), "losses 全有限")
act.disable()
off = act.losses(torch.randn(2, 16), torch.randn(2, 16))
check(all(float(v.detach()) == 0.0 for v in off.values()), "disable() 回滚：loss 全 0")

print(f"\n[selftest] {sum(OK)}/{len(OK)}", "ALL PASS" if all(OK) else "HAS FAIL")
sys.exit(0 if all(OK) else 1)
