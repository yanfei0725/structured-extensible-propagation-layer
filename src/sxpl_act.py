# -*- coding: utf-8 -*-
"""SXPL ACT：Anti-Collapse Training 抗塌缩约束模块（对齐用户方案，SDS/4b5sds 口径）。

针对 100-step 实测暴露的 eff_rank 3072→64 塌缩 + coupling rho 放大 1.18。
本模块是独立的 loss/约束组件，供 sxpl_shadow_train.py 组合进训练目标。

四刀 + ACT 完整实现：
  第一刀 rho 约束：rho = sigmoid(rho_raw) * 0.9，硬保证 <1（阻尼，波平息）。
  第二刀 反塌缩：VICReg 方差下限 + 协方差去冗余（256 维辅助投影）+ 群体正交正则。
  第三刀 保护高频：Spatial 用残差式 X + Conv(X)（原始特征穿透）；Group Mixer 稀疏化。
  第四刀 输出干预：scale 从 1e-6 提到 1e-3，delta 前 LayerNorm 控幅度。
  ACT 增补：SIGReg 分组随机投影分布约束；双视图 stop-grad 一致性；
            可预测残差分解；Coupling trust-region（近零 + warmup + α_max）。

默认开启；PYRAGATE_SXPL_ACT=0 回滚（loss 全 0，等价旧训练目标）。
全部数学在 CPU 可验证，不依赖 GPU kernel。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ACTConfig", "act_enabled", "bounded_rho", "vicreg_loss",
    "orthogonal_loss", "SpatialResidualConv", "SparseGroupMixer",
    "SIGReg", "predictable_residual", "view_consistency_loss",
    "TrustRegionCoupling", "SXPLACT",
]


def act_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_SXPL_ACT", "1")).lower() not in ("0", "false", "no", "off")


@dataclass
class ACTConfig:
    dim: int = 3072
    proj_dim: int = 256             # VICReg 辅助投影维度（方案建议 256）
    gamma_var: float = 1.0          # 方差下限
    lam_var: float = 0.05
    lam_cov: float = 0.05
    lam_orth: float = 0.01
    lam_sigreg: float = 0.0         # 第二阶段启用
    lam_inv: float = 0.0            # 第二阶段启用
    sig_samples: int = 64           # SIGReg 随机投影采样数
    sig_ts: int = 8                 # SIGReg t 采样点
    rho_max: float = 0.9            # 第一刀：rho 硬上界 <1
    alpha_max: float = 0.1          # trust-region 调制上界
    coupling_warmup_frac: float = 0.2
    total_steps: int = 100
    out_scale: float = 1e-3         # 第四刀：输出 scale 1e-6 → 1e-3
    enabled: bool = True

    def summary(self) -> dict:
        return {k: getattr(self, k) for k in (
            "dim", "proj_dim", "gamma_var", "lam_var", "lam_cov", "lam_orth",
            "lam_sigreg", "lam_inv", "rho_max", "alpha_max",
            "coupling_warmup_frac", "out_scale", "enabled")}


# ---- 第一刀：rho 硬约束 ----
def bounded_rho(rho_raw: torch.Tensor, rho_max: float = 0.9) -> torch.Tensor:
    """rho = sigmoid(raw)*rho_max，硬保证 0<rho<rho_max<1（阻尼，波必平息）。"""
    return torch.sigmoid(rho_raw) * float(rho_max)


# ---- 第二刀：VICReg 方差 + 协方差（256 维辅助投影）----
def vicreg_loss(z: torch.Tensor, gamma: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """z:[B,N,D_proj]。var 防通道失活，cov 防通道冗余。返回 (L_var, L_cov)。"""
    if z.numel() == 0:
        return z.sum() * 0.0, z.sum() * 0.0
    # 方差：每个投影维的 std 低于 gamma 才罚
    std = z.float().std(dim=0, unbiased=False)            # [D_proj]
    l_var = F.relu(float(gamma) - std).pow(2).mean()
    # 协方差：中心化后非对角元平方（去冗余）
    zc = z.float() - z.float().mean(dim=0, keepdim=True)
    if z.shape[0] <= 1:
        l_cov = z.new_zeros(())
    else:
        cov = (zc.T @ zc) / (z.shape[0] - 1)
        d = cov.shape[0]
        mask = ~torch.eye(d, dtype=torch.bool, device=cov.device)
        l_cov = cov[mask].pow(2).mean()
    return l_var, l_cov


# ---- 正交正则：群体混合矩阵行正交 ----
def orthogonal_loss(m: torch.Tensor) -> torch.Tensor:
    """m:[G,G] 群体混合矩阵，罚 M·M^T 偏离单位阵（防群体表征趋同）。"""
    mm = m.float() @ m.float().T
    return (mm - torch.eye(mm.shape[0], device=mm.device)).pow(2).mean()


# ---- 第三刀：空间残差形式（原始特征穿透，防过度平滑）----
class SpatialResidualConv(nn.Module):
    """h_spatial = X + Conv3D(X) —— 原始特征直接穿透，不被卷积抹平。"""

    def __init__(self, dim: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv3d(dim, dim, kernel, padding=kernel // 2, groups=dim, bias=False)
        nn.init.zeros_(self.conv.weight)      # Step-0：h = X + 0

    def forward(self, x5: torch.Tensor) -> torch.Tensor:
        v = x5.permute(0, 4, 1, 2, 3)
        return (x5 + self.conv(v).permute(0, 2, 3, 4, 1))


# ---- 第三刀：稀疏 Group Mixer（只让相邻群体交互）----
class SparseGroupMixer(nn.Module):
    """群体混合矩阵带三对角 mask，只让相邻群体交互，不全连接互看。"""

    def __init__(self, groups: int, group_dim: int, dim: int, sparse: bool = True):
        super().__init__()
        self.g, self.dg, self.d = groups, group_dim, dim
        self.map = nn.Linear(dim, groups * group_dim, bias=False)
        self.mix = nn.Parameter(torch.eye(groups))
        self.out = nn.Linear(groups * group_dim, dim, bias=False)
        if sparse:
            # 三对角 mask：只相邻群体
            idx = torch.arange(groups)
            mask = (torch.abs(idx[:, None] - idx[None, :]) <= 1).float()
            self.register_buffer("mask", mask)
        else:
            self.register_buffer("mask", torch.ones(groups, groups))
        nn.init.zeros_(self.out.weight)      # Step-0 恒等

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        z = self.map(x).reshape(b, n, self.g, self.dg)
        a = self.mix * self.mask            # 稀疏化
        zp = torch.einsum("bngd,gh->bnhd", z, a)
        return self.out(zp.reshape(b, n, self.g * self.dg))

    def ortho(self) -> torch.Tensor:
        return orthogonal_loss(self.mix * self.mask)


# ---- SIGReg：随机投影特征函数匹配高斯（分组，组内中心化）----
class SIGReg(nn.Module):
    def __init__(self, proj_dim: int, n_samples: int = 64, n_ts: int = 8, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        a = torch.randn(proj_dim, n_samples, generator=g)
        a = a / a.norm(dim=0, keepdim=True)              # 单位方向
        self.register_buffer("a", a)
        self.register_buffer("t", torch.linspace(0.5, 3.0, n_ts))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z:[B,N,D_proj]，按 batch 分组、组内中心化。小样本组自动跳过。"""
        if z.shape[0] < 4:
            return z.sum() * 0.0
        zc = z.float() - z.float().mean(dim=1, keepdim=True)   # 组内中心化
        u = torch.einsum("bnd,dk->bnk", zc, self.a)
        loss = z.new_zeros(())
        for t in self.t:
            phi_hat = torch.exp(1j * t * u).mean(dim=1)        # [B,K]
            phi_g = torch.exp(-t * t / 2)
            loss = loss + (phi_hat.abs() - phi_g).pow(2).mean()
        return loss / len(self.t)


# ---- 可预测残差分解 ----
def predictable_residual(r: torch.Tensor, h: torch.Tensor,
                         target: Optional[nn.Module] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """R = R_predictable + R_uncertain。返回 (R_p, R_full诊断)。

    target: 轻量目标构造器 F_target(R,H,C)；None 时用局部时空一致性近似
    （3x3x3 局部均值，但保留运动边缘：用原残差与局部均值的加权和）。
    """
    r_full = r.detach()
    if target is None:
        if r.ndim == 5:     # [B,C,T,H,W]
            local = F.avg_pool3d(r_full.float(), (1, 3, 3), stride=1, padding=(0, 1, 1))
        elif r.ndim == 4:   # [B,T,H,W]
            local = F.avg_pool2d(r_full.float(), 3, stride=1, padding=1)
        else:
            return r_full, r_full
        # 不把高频当噪声：R_p = 0.5*局部结构 + 0.5*原残差
        rp = 0.5 * local + 0.5 * r_full.float()
        return rp.detach(), r_full
    return target(r_full, h).detach(), r_full


# ---- 双视图一致性（stop-gradient）----
def view_consistency_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """||sg(Z1) - Z2||^2，必须与 VICReg 配合（防两个视图都输出常量）。"""
    return F.mse_loss(z2.float(), z1.float().detach())


# ---- Trust-Region Coupling：近零 + 有界 + warmup ----
class TrustRegionCoupling(nn.Module):
    def __init__(self, dim: int, alpha_max: float = 0.1, warmup_frac: float = 0.2):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.warmup_frac = float(warmup_frac)
        self.beta_s = nn.Parameter(torch.tensor(-6.0))   # sigmoid(-6)≈0.0025 近零
        self.beta_f = nn.Parameter(torch.tensor(-6.0))
        self.q_s = nn.Linear(dim, dim, bias=False)
        self.q_f = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.q_s.weight)
        nn.init.zeros_(self.q_f.weight)
        self.step = 0

    def alpha(self) -> Tuple[torch.Tensor, torch.Tensor]:
        a_s = self.alpha_max * torch.sigmoid(self.beta_s)
        a_f = self.alpha_max * torch.sigmoid(self.beta_f)
        return a_s, a_f

    def warmup_scale(self) -> float:
        """Coupling warmup：前 warmup_frac 步从 0 线性升到 1。"""
        w = max(1, int(self.warmup_frac * 100))
        return min(1.0, (self.step + 1) / w)

    def forward(self, p_s: torch.Tensor, p_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        a_s, a_f = self.alpha()
        g = self.warmup_scale()
        ms = 1.0 + g * a_s * torch.tanh(self.q_s(p_f.float()).to(p_s.dtype))
        mf = 1.0 + g * a_f * torch.tanh(self.q_f(p_s.float()).to(p_f.dtype))
        ps, pf = p_s * ms, p_f * mf
        rho_s = ps.float().pow(2).mean().sqrt() / (p_s.float().pow(2).mean().sqrt() + 1e-6)
        rho_f = pf.float().pow(2).mean().sqrt() / (p_f.float().pow(2).mean().sqrt() + 1e-6)
        return ps, pf, {"rho_s": float(rho_s.detach()), "rho_f": float(rho_f.detach()),
                        "alpha_s": float(a_s.detach()), "alpha_f": float(a_f.detach()),
                        "warmup": g}


# ---- 总装 ----
class SXPLACT(nn.Module):
    """ACT 总装：投影头 + SIGReg + 输出 LayerNorm/scale（不进正式输出）。"""

    def __init__(self, cfg: ACTConfig, groups: int = 8, group_dim: int = 64):
        super().__init__()
        self.cfg = cfg
        self.enabled = bool(cfg.enabled) and act_enabled()
        self.proj_s = nn.Linear(cfg.dim, cfg.proj_dim, bias=False)
        self.proj_f = nn.Linear(cfg.dim, cfg.proj_dim, bias=False)
        self.sigreg = SIGReg(cfg.proj_dim, cfg.sig_samples, cfg.sig_ts)
        self.out_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False)
        self.spatial = SpatialResidualConv(cfg.dim)
        self.mixer = SparseGroupMixer(groups, group_dim, cfg.dim)
        self.coupling = TrustRegionCoupling(cfg.dim, cfg.alpha_max, cfg.coupling_warmup_frac)
        self.rho_raw = nn.Parameter(torch.tensor(-2.0))
        self.telemetry: Dict = {}

    def disable(self) -> "SXPLACT":
        self.enabled = False
        return self

    def enable(self) -> "SXPLACT":
        self.enabled = True
        return self

    def rho(self) -> torch.Tensor:
        return bounded_rho(self.rho_raw, self.cfg.rho_max)

    def delta(self, p: torch.Tensor) -> torch.Tensor:
        """第四刀：delta 前 LayerNorm + scale 1e-3（不再 1e-6 锁死）。"""
        return self.cfg.out_scale * self.out_norm(p.float()).to(p.dtype)

    def losses(self, p_s: torch.Tensor, p_f: torch.Tensor,
               z2: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """返回各约束 loss（未加权），供训练组合。disabled 时全 0。"""
        zero = p_s.sum() * 0.0
        if not self.enabled:
            return {k: zero for k in ("var", "cov", "orth", "sigreg", "inv")}
        z_s = self.proj_s(p_s.float().reshape(-1, p_s.shape[-1]))
        z_f = self.proj_f(p_f.float().reshape(-1, p_f.shape[-1]))
        v_s, c_s = vicreg_loss(z_s, self.cfg.gamma_var)
        v_f, c_f = vicreg_loss(z_f, self.cfg.gamma_var)
        out = {
            "var": (v_s + v_f) / 2,
            "cov": (c_s + c_f) / 2,
            "orth": self.mixer.ortho(),
            "sigreg": self.sigreg(z_s) if self.cfg.lam_sigreg > 0 else zero,
            "inv": zero,
        }
        if z2 is not None and self.cfg.lam_inv > 0:
            out["inv"] = view_consistency_loss(z_s, z2)
        return out

    def summary(self) -> dict:
        return {"enabled": self.enabled, "cfg": self.cfg.summary(),
                "rho": float(self.rho().detach()), "alpha": self.coupling.alpha(),
                "coupling_warmup": self.coupling.warmup_scale()}
