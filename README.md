# SXPL — Structured eXtensible Propagation Layer

**结构化可扩展传播层**

> From Feature Transformation to Structured Propagation.
> 从特征变换，走向结构化信息传播。

| | |
|---|---|
| Repository | `structured-extensible-propagation-layer` |
| Project type | Experimental Neural Architecture / 实验性神经网络架构 |
| Status | Experimental / 实验阶段 — **not** validated as a drop-in FFN replacement |
| First commit | 2026-12-08 |
| Name history | DPL (Dual-Domain Propagation Layer) → SPL (Structured Propagation Layer) → **SXPL** (Structured eXtensible Propagation Layer), all on 2026-12-08. See [CHANGELOG](CHANGELOG.md). |

### Why SXPL | 为什么叫 SXPL

| Term | Meaning | 含义 |
|---|---|---|
| **S**tructured | Structured information organization | 结构化信息组织 |
| e**X**tensible | Extensible propagation domains | 可扩展的传播域 |
| **P**ropagation | The core computational mechanism | 核心计算机制 |
| **L**ayer | A neural-network computation layer, **not** a standalone generative model | 神经网络计算层，**而非**独立生成模型 |

中文：「结构化」指信息按结构组织；「可扩展」指传播域可插拔扩展；「传播」是核心计算机制；
「层」明确它是神经网络中的计算层，而不是一个独立生成模型。

---

## 1. Introduction | 项目介绍

### English

SXPL is an experimental neural architecture for spatiotemporal generative models. Instead of
relying exclusively on conventional feed-forward feature transformation, SXPL introduces a
**dual-domain structured propagation** mechanism: information is propagated and coordinated
across a *spatial* domain (local spatiotemporal neighborhoods) and a *functional* domain
(learned functional groups), then coupled bidirectionally and integrated back into the state.

The central idea: information should not merely be *transformed* — it should be *propagated*
along structured spatial, temporal and functional relationships.

### 中文

SXPL 是一种面向时空生成模型的实验性神经网络架构。它不完全依赖传统前馈特征变换，而是引入
**双域结构化传播**机制：信息在*空间域*（局部时空邻域）与*功能域*（可学习的功能群体）中分别传播，
经双向耦合后整合回状态。

核心思想：信息不应仅仅被*变换*，更应沿着结构化的空间、时间与功能关系进行*传播*。

---

## 2. Core Architecture | 核心架构

```
Input Representation 输入特征表示
        │
        ├──▶ Spatial Ripple 空间涟漪传播 ──▶ Local Spatial Interaction 局部空间交互
        │                                            │
        └──▶ Functional Ripple 功能涟漪传播 ─▶ Functional Relationship 功能关系传播
                                                      │
                        Cross-Domain Coupling 跨域耦合与双向调制
                                                      │
                        Integrated Propagation Representation 融合传播表征
```

See [`assets/architecture.svg`](assets/architecture.svg) for the original architecture diagram.

**Spatial Ripple | 空间涟漪传播**
- EN: 3×3×3 depthwise conv over local spatiotemporal neighborhoods; preserves spatial
  organization and local dependencies. A space mask controls the valid range — it does **not**
  claim to save computation. No global N×N adjacency is ever built.
- 中文：在局部时空邻域用 3×3×3 深度卷积传播信息，保留空间组织与局部依赖。Space Mask 只控制
  有效范围，**不冒充**省计算；不构建全局 N×N 邻接矩阵。

**Functional Ripple | 功能涟漪传播**
- EN: `G` learned functional groups; group-level coupling `A_f(C) = A_f⁰ + ΔA_f(C)` with a
  shared low-rank semantic increment; optional selective Query/KV gather. Groups learn their
  roles — no semantics are hard-coded, and no per-token large coupling network is built.
- 中文：`G` 个可学习功能群体；群体级耦合 `A_f(C) = A_f⁰ + ΔA_f(C)`，语义增量共享低秩；可选选择性
  Query/KV Gather。群体职责由训练形成，不硬编码语义，也不为每个 token 建大型耦合网络。

**Cross-Domain Coupling | 跨域耦合**
- EN: bounded bidirectional modulation, not a plain sum:
  `P̃_s = P_s ⊙ (1 + γ_s·g·tanh(Proj(P_f)))`, `P̃_f = P_f ⊙ (1 + γ_f·g·tanh(Proj(P_s)))`,
  `P_SXPL = P̃_s + P̃_f`. γ is tanh/sigmoid-parameterized (< cap) and `g` is an ACT warmup factor.
- 中文：有界双向调制而非简单相加：`P̃_s = P_s ⊙ (1 + γ_s·g·tanh(Proj(P_f)))`，
  `P̃_f = P_f ⊙ (1 + γ_f·g·tanh(Proj(P_s)))`，`P_SXPL = P̃_s + P̃_f`。γ 经参数化有界，
  `g` 为 ACT 抗塌缩 warmup 因子。

**State Update | 状态更新**
- EN: first-order single step `Q' = Q + α·Norm(P_SXPL)`; α is softplus-parameterized and starts
  ≈0, so step-0 is strictly identity (asserted in selftest). No global second-order velocity state.
- 中文：一阶单步 `Q' = Q + α·Norm(P_SXPL)`；α 经 softplus 参数化、起点≈0，Step-0 严格恒等
  （自测断言）；不保留全局二阶速度状态。

Full math: [`docs/MATH.md`](docs/MATH.md).

---

## 3. Design Principles | 设计原则

| English | 中文 |
|---|---|
| Structured Propagation — account for spatial, temporal and functional relationships | 结构化传播——考虑空间、时间与功能关系 |
| Dual-Domain Interaction — spatial and functional computations cooperate | 双域交互——空间与功能计算相互协作 |
| Selective Computation — avoid dense global interaction when local/grouped suffices | 选择性计算——局部/分组够用时避免稠密全局交互 |
| Independent Learning — learn its own representations, no FFN weight inheritance/distillation | 独立学习——自主学习表征，不继承/蒸馏 FFN |
| Hardware-Aware — design computation and memory access for real GPUs | 硬件感知——面向真实 GPU 设计计算与访存 |

---

## 4. Research Directions | 研究方向

| English | 中文 |
|---|---|
| Representation collapse prevention | 表征坍缩防护 |
| Residual structure learning | 残差结构学习 |
| Temporal state propagation | 时间状态传播 |
| Matrix-free spatial operators | 无显式矩阵空间算子 |
| Separable spatiotemporal computation | 可分离时空计算 |
| Asynchronous execution | 异步执行 |
| Double-buffered data pipelines | 双缓冲数据流水线 |
| Hardware-aware kernel optimization | 硬件感知算子优化 |
| X3D runtime integration | X3D 运行时集成 |

---

## 5. Current Status | 当前状态

**Experimental / 实验阶段.** Current focus: independent propagation representation learning;
preventing effective-rank and group-level collapse; cross-domain coupling stability; residual
learning objectives; efficient spatiotemporal computation and GPU execution.

Preliminary training experiments are complete, but representation stability, generalization and
computational advantage are **not yet established**. SXPL is **not** validated as a drop-in
replacement for conventional feed-forward layers.

中文：目前处于实验阶段，重点是独立传播表征学习、防止有效秩与群体级坍缩、跨域耦合稳定性、
残差学习目标、高效时空计算与 GPU 执行。已完成初步训练实验，但表征稳定性、泛化能力与计算优势
**尚未充分验证**，**尚非**传统前馈层的即插即用替代方案。

---

## 6. Project Philosophy | 项目理念

> Information should not merely be transformed. It should be propagated through structured relationships.
> 信息不应仅仅被变换，更应沿着结构化关系进行传播。

---

## 7. Repository Governance | 仓库治理（从第一个 Commit 起）

This repository is set up to establish priority and provenance from the very first commit.

本仓库从第一个 Commit 起即建立原创性与来源记录。

1. **Authors & contributors | 作者与贡献者** — see [`AUTHORS`](AUTHORS). Every contribution is
   attributed; do not rewrite history to erase attribution.
2. **Architecture change log | 架构变更记录** — [`CHANGELOG.md`](CHANGELOG.md) records date,
   reason and the corresponding experiment for every architectural change.
3. **Immutable releases | 不可随意覆盖的 Release** — published tags/releases are immutable;
   fixes are new versions, never overwrites. See [`RELEASE_POLICY.md`](RELEASE_POLICY.md).
4. **Experiment provenance | 实验溯源** — [`EXPERIMENTS.md`](EXPERIMENTS.md) lists configs,
   logs and SHA-256 of key checkpoints. Hashes are real values measured on 2026-12-08.
5. **Prior-art attribution | 既有技术与论文归属** — [`NOTICE.md`](NOTICE.md) states what is
   original here and what builds on published techniques. Related work is attributed, not implied.

---

## 8. Quick Start | 快速开始

```bash
pip install torch
python examples/minimal_example.py
```

Verified output (CPU, torch 2.x): `output=(2, 2, 4, 4, 64) grad_ok=True step0_max_delta=0.000000`.

No dependency on the parent project; no checkpoint or file I/O.

---

## 9. License | 许可

See [LICENSE](LICENSE). Prior art and third-party techniques are attributed in [NOTICE.md](NOTICE.md).
