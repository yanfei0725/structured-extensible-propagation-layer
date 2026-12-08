# NOTICE — Prior Art & Attribution | 既有技术与论文归属

This file states what is original to SXPL and what builds on published techniques.
本文件说明 SXPL 的原创部分，以及建立在哪些已发表技术之上。Attribution is explicit, not implied.

---

## Original to this repository | 本仓库原创

- The SXPL architecture as a whole: dual-domain (spatial + functional) **structured propagation**
  with group-level low-rank functional coupling and bounded bidirectional cross-domain modulation,
  integrated as a first-order state update — conceived 2026-12-08 by Yanfei (GitHub yanfei0725).
  SXPL 整体架构：双域结构化传播 + 群体级低秩功能耦合 + 有界双向跨域调制 + 一阶状态更新。
- The ACT anti-collapse coupling wiring (bounded γ < cap + warmup g) inside the core forward.
  ACT 抗塌缩耦合接线（有界 γ + warmup）。
- The side-chain ("shadow") learning scheme where SXPL learns alongside a frozen-to-it backbone
  without entering backbone output.
  旁挂（shadow）学习方案：随主线学习但不进入主线输出。
- The design principles and the "independent learning, no FFN inheritance/distillation" stance.
  设计原则与"独立学习、不继承/蒸馏 FFN"的立场。

## Published techniques referenced or inspired | 引用的已发表技术

SXPL does **not** claim the following. They are acknowledged as prior art or implementation
dependencies.

SXPL **不**声称以下内容为原创，均明确归属。

| Technique | Attribution | Relation to SXPL |
|---|---|---|
| Depthwise separable convolution | Chollet, *Xception* (2017); Sifre, *Rigid-Motion Scattering* (2014) | Spatial Ripple uses 3×3×3 depthwise conv as a local operator — a standard primitive, not claimed as novel. 空间涟漪使用标准 depthwise conv 作为局部算子。 |
| Low-rank / bottleneck adaptation | LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR 2022) | Low-rank semantic increment `ΔA_f(C)` uses the same low-rank idea; SXPL's increment couples functional groups, not weights. 低秩语义增量借鉴同一思想，但作用于功能群体耦合而非权重。 |
| RoPE / rotary position encoding | Su et al., *RoFormer* (2021) | Used in the parent model's attention; not part of SXPL's novelty. 父模型 attention 使用，非 SXPL 创新。 |
| FlashAttention-2 | Dao, *FlashAttention-2* (2023) | Parent project uses a Triton FA2 attention backend; SXPL's contribution is orthogonal to attention kernels. 父项目使用 FA2 后端，SXPL 与 attention kernel 正交。 |
| VICReg / variance-invariance-covariance regularization | Bardes et al., *VICReg* (ICLR 2022) | ACT objectives include a VICReg-style term; SXPL does not claim the regularizer itself. ACT 目标含 VICReg 风格项，不声称原创该正则。 |
| Contrastive / SIGReg-style regularization | (various self-supervised works) | Used as auxiliary anti-collapse losses in ACT; attributed as prior art. 作为 ACT 辅助损失，归属既有技术。 |
| SARA (semantically adaptive relational alignment) | *SARA: Semantically Adaptive Relational Alignment for Video Diffusion Models*, arXiv:2605.07800 | Parent project's iSARA line draws on SARA's relation-alignment idea; SXPL is a separate architecture and does not incorporate SARA's V-JEPA/SAM3.1 pipeline. 父项目 iSARA 借鉴其关系对齐思想；SXPL 为独立架构，不含 SARA 流程。 |
| iREPA / REPA (representation alignment) | REPA: Yu et al., *Representation Alignment for Generation* (2024); iREPA follow-ups | Parent project's REPA/CREPA alignment follows published representation-alignment practice; not SXPL novelty. 父项目 REPA/CREPA 遵循已发表实践，非 SXPL 创新。 |
| X3D caching / reuse | (parent project's own X3D runtime) | X3D integration is a research direction; distinct from SXPL's propagation math. X3D 集成为研究方向，与 SXPL 传播数学不同。 |

## Scope | 边界

SXPL is an **experimental architecture**. It is not a validated replacement for feed-forward
layers, and this repository makes no claim of superiority over prior work without the
experiments listed in [EXPERIMENTS.md](EXPERIMENTS.md).
SXPL 是实验性架构，非已验证的前馈层替代；在没有 EXPERIMENTS.md 所列实验支撑前，本仓库不声称优于既有工作。

## Questions | 归属问题

If a technique is missing or misattributed here, open an issue with the citation; corrections
are appended, not silently rewritten.
如发现遗漏或误归属，请附引用提 issue；更正以追加方式记录，不静默改写。
