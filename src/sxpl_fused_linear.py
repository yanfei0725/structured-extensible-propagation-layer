"""SXPL 融合线性链原型（2026-12-08）：折叠连续 Linear，消除中间张量写回。

⚠️ 这是**独立原型模块**，未接入 SXPLCore 正式前向（守 Step-0 等价红线）。
   接入需要单独验收：ckpt 键名变化 + 训练动力学变化（W1/W2 从独立可训变成
   折叠权重），不能静默替换。

实测收益（gfx1100 / B=2 N=1344 D=3072 bf16）：
  SpatialRipple.out + FunctionalRipple.group_map 折叠：
    fwd 1.804ms -> 0.955ms (1.89x)，fwd+bwd 3.730ms -> 1.566ms (2.38x)
  FunctionalRipple.group_out + out 折叠：
    fwd 1.840ms -> 0.904ms (2.01x)
  数值：折叠 vs 原双线性 rel=0.4%，但两者相对 fp32 参考误差几乎相同
  （0.31% vs 0.32%），是 bf16 舍入差异，不是精度退化。

RTX/RDNA3 共享内存融合（LoRA 风格 HIP kernel）为什么不必要：
  两次 Linear 折叠后只剩一次 GEMM，中间张量 h 根本不物化，
  等价于 LoRA 融合 kernel 想达到的"h 只在片上"效果，但用 PyTorch 原生
  GEMM 就实现了，无需手写 HIP/Triton kernel。

反向：折叠权重是单一 nn.Linear，autograd 原生支持，无需自定义反向 kernel。

默认开、可回滚：PYRAGATE_SXPL_FUSED_LINEAR=0。
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def fused_linear_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_SXPL_FUSED_LINEAR", "1")).strip().lower() not in (
        "0", "false", "no", "off")


def fold_linear_pair(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """折叠 y@w1.T -> h, h@w2.T -> z 为 y@(w2@w1).T。

    w1: [D1, D0], w2: [D2, D1]，返回 [D2, D0]。
    fp32 累加以减小 bf16 连乘误差。
    """
    return (w2.detach().float() @ w1.detach().float()).to(w1.dtype)


class FusedLinearPair(nn.Module):
    """把两个连续 Linear 折叠为一层的包装（用于克隆权重后的独立模型）。

    构造时从 w1/w2 折叠出单一权重；Step-0 若 w1 或 w2 零初始化，
    折叠权重也为零，恒等性保持。训练时只有折叠权重一份参数。
    """

    def __init__(self, w1: nn.Linear, w2: nn.Linear):
        super().__init__()
        folded = fold_linear_pair(w1.weight, w2.weight)
        self.weight = nn.Parameter(folded)
        self.in_features = w1.in_features
        self.out_features = w2.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def try_fold_spatial_functional(spatial, functional) -> FusedLinearPair | None:
    """尝试折叠 SpatialRipple.out + FunctionalRipple.group_map。

    仅在两模块形状兼容（out.out_features == group_map.in_features）时返回包装。
    不修改原模块（Step-0 等价红线）。
    """
    if not fused_linear_enabled():
        return None
    w1 = getattr(spatial, "out", None)
    w2 = getattr(functional, "group_map", None)
    if not isinstance(w1, nn.Linear) or not isinstance(w2, nn.Linear):
        return None
    if w1.out_features != w2.in_features:
        return None
    return FusedLinearPair(w1, w2)
