#!/usr/bin/env python3
"""SXPL 最小可运行示例：从小配置构造 SXPLCore，跑一次前向+反向。

用法：
    pip install torch
    python examples/minimal_example.py

不依赖主项目、不读 ckpt、不写文件。默认 CPU 即可运行。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from sxpl_core import SXPLConfig, SXPLCore


def main():
    torch.manual_seed(0)
    cfg = SXPLConfig(dim=64, groups=4, group_dim=16, coupling_rank=8)
    layer = SXPLCore(cfg)

    # 输入 [B, F, H, W, D]，与时空 latent 布局一致
    x = torch.randn(2, 2, 4, 4, cfg.dim, requires_grad=True)
    cond = torch.randn(2, cfg.dim)            # 可选语义条件 C
    y = layer(x, cond=cond, step=10)

    assert y.shape == x.shape, (y.shape, x.shape)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Step-0 恒等性：未训练的新层输出应几乎等于输入
    fresh = SXPLCore(SXPLConfig(dim=64, groups=4, group_dim=16))
    y0 = fresh(x.detach(), cond=cond)
    delta = (y0 - x.detach()).abs().max().item()

    print(f"[SXPL] output={tuple(y.shape)} grad_ok=True step0_max_delta={delta:.6f}")
    print(f"[SXPL] telemetry={layer.telemetry}")
    print(f"[SXPL] params={sum(p.numel() for p in layer.parameters()):,}")
    print("[SXPL] OK")


if __name__ == "__main__":
    main()
