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
| License | Apache License 2.0 / Apache 2.0 许可证 |
| Name history | DPL → SPL → **SXPL** (2026-12-08), see [CHANGELOG](CHANGELOG.md) |

---

## 0. Why SXPL | 为什么叫 SXPL

| Letter | Stands for | Meaning | 含义 |
|---|---|---|---|
| **S** | Structured | Structured information organization | 结构化信息组织 |
| e**X** | eXtensible | Extensible propagation domains (pluggable) | 可扩展的传播域（可插拔） |
| **P** | Propagation | The core computational mechanism | 核心计算机制 |
| **L** | Layer | A neural-network computation layer, **not** a standalone generative model | 神经网络计算层，**而非**独立生成模型 |

中文：结构化指信息按结构组织；可扩展指传播域可插拔扩展；传播是核心计算机制；
层明确它是神经网络中的计算层，而不是一个独立生成模型。

---

## 1. Introduction | 项目介绍

SXPL is an experimental neural architecture for spatiotemporal generative models. Instead of
relying exclusively on conventional feed-forward feature transformation, SXPL introduces a
**dual-domain structured propagation** mechanism: information propagates through a *spatial*
domain (local spatiotemporal neighborhoods) and a *functional* domain (learned functional
groups), then is bidirectionally coupled and integrated back into the state.

The central idea: information should not merely be *transformed* — it should be *propagated*
along structured spatial, temporal and functional relationships.

SXPL 是一种面向时空生成模型的实验性神经网络架构。它不完全依赖传统前馈特征变换，而是引入
**双域结构化传播**机制：信息在空间域（局部时空邻域）与功能域（可学习功能群体）中分别传播，
经双向耦合后整合回状态。核心思想：信息不应仅仅被*变换*，更应沿着结构化的空间、时间与功能
关系进行*传播*。

---

## 2. Core Architecture | 核心架构

![SXPL architecture](assets/architecture.svg)

![SXPL dataflow](assets/chart_dataflow.svg)

**Spatial Ripple | 空间涟漪**
- EN: 3×3×3 depthwise conv over local spatiotemporal neighborhoods; preserves spatial
  organization and local dependencies. A space mask controls valid range only — it does **not**
  claim to save computation. No global N×N adjacency is built.
- 中文：在局部时空邻域用 3×3×3 深度卷积传播信息，保留空间组织与局部依赖。Space Mask 只控制有效
  范围，**不冒充**省计算；不构建全局 N×N 邻接矩阵。

**Functional Ripple | 功能涟漪**
- EN: `G` learned functional groups with group-level coupling `A_f(C) = A_f⁰ + ΔA_f(C)`
  (shared low-rank semantic increment); optional selective Query/KV gather. Groups learn their
  roles — no semantics are hard-coded.
- 中文：`G` 个可学习功能群体，群体耦合 `A_f(C) = A_f⁰ + ΔA_f(C)`（共享低秩语义增量），可选选择性
  Query/KV Gather；群体职责由训练形成，不硬编码语义。

**Cross-Domain Coupling | 跨域耦合**
- EN: bounded bidirectional modulation — `P̃_s = P_s ⊙ (1 + γ_s·g·tanh(Proj(P_f)))`, `P̃_f`
  symmetric, `P_SXPL = P̃_s + P̃_f`. γ is parameterized below a cap; `g` is an ACT warmup factor.
  Telemetry tracks ρ_s/ρ_f.
- 中文：有界双向调制——`P̃_s = P_s ⊙ (1 + γ_s·g·tanh(Proj(P_f)))`，`P̃_f` 对称，
  `P_SXPL = P̃_s + P̃_f`；γ 经参数化有界，g 为 ACT warmup 因子，监控 ρ_s/ρ_f。

**State Update | 状态更新**
- EN: first-order single step `Q' = Q + α·Norm(P_SXPL)`; α≈0 at init, so step-0 is strictly
  identity (asserted in the selftest).
- 中文：一阶单步 `Q' = Q + α·Norm(P_SXPL)`；α 起点≈0，Step-0 严格恒等（自测断言）。

Full math | 完整数学定义: [docs/MATH.md](docs/MATH.md).

---

## 2b. Where SXPL sits: the production FFN slot | SXPL 在 FFN 槽位的位置

EN: In the parent backbone (`UViTBlock`, dim=3072) the original 4×-expanded SwiGLU FFN
(75.553 M params/block) is replaced by `_SXPLFFN` (`ffn_type=sxpl`). Because SXPL is
**same-dimensional structured propagation** (`DPLConfig.no_ffn_expansion = True`), it drops
the feed-forward capacity: one block's FFN falls 75.553 M → 6.425 M, flipping the block's
FFN:attn ratio from 2:1 to 1:6. Four backfill components were added so the model is not
structurally under-capacitated. They are **additive, not alternatives**:

中文：在生产主干（`UViTBlock`，dim=3072）里，原来的 4× 扩张 SwiGLU FFN（每块 75.553 M 参数）
被 `_SXPLFFN`（`ffn_type=sxpl`）替换。由于 SXPL 是**同维结构化传播**
（`DPLConfig.no_ffn_expansion = True`），前馈容量被抽掉：单块 FFN 从 75.553 M 掉到 6.425 M，
块内 FFN:attn 从 2:1 反转成 1:6。为补回容量加了四个回填组件，它们是**叠加关系，不是二选一**：

| # | Component | Params / placement | Forward contribution | Rollback | 组件 |
|---|---|---|---|---|---|
| 0 | **SXPL / DPLCore** | 6.425 M per block, all 16 blocks | `y = core(x, grid)` (spatial + functional ripple → bounded coupling → state update) | `ffn_type=hg/swiglu` | 主体，每块 6.425 M，16 块全挂 |
| 1 | **SwiGLU low-rank backfill** | +18.87 M/block, `h=hidden×0.25=2048`, all 16 blocks | `y = y + exp_up(silu(exp_gate(x))·exp_down(x))` | `PYRAGATE_SXPL_FFN_EXPAND=0` | FFN 容量回填①，全 16 块 |
| 2 | **ParallelMultiCore** | every 4 blocks (≈4 of 16), `rank=1024/out_rank=768` | `y = y + W_o[αA(H)+βB(H)+γC(H)]` | `PYRAGATE_MULTICORE_EVERY=0` or `PYRAGATE_SXPL_FFN_CORE=swiglu` | 论文三核并行，每 4 块 1 个 |
| 3 | **R2 joint J15/18/19/23** | every 4 blocks | four zero-init residual operators; J19 = frequency-aware detail reconstruction | `PYRAGATE_R2_JOINT_EVERY=0` / per-op `PYRAGATE_Jxx=0` | 联合残差旁路，每 4 块 1 个 |
| 4 | **PL-X four components** | every 8 blocks (2 of 16), 2.17 M each, default-on since 2026-12-11 with zero-init gate | `y = y + tanh(out_gate)·damping·(multi_rate + cross_mem + rank_expand)` | `PYRAGATE_PLX_EVERY=0` / `PYRAGATE_PLX=0` | 多速率状态/跨深度记忆/自适应阻尼/选择性容量 |

Notes | 说明:
- All four additions are **zero-start identity** at step 0 — the parent checkpoint is not
  perturbed on load. Measured: PL-X `|PLX(x)|max = 0.0` with the zero-init gate;
  rollback `PYRAGATE_PLX_ZEROSTART=0` restores the old non-identity behavior.
  四个组件 step 0 全部恒等起步，加载父 ckpt 不扰动输出。PL-X 零起步门实测 `|PLX(x)|max=0.0`。
- `PYRAGATE_SXPL_FFN_SCOPE=full` (default) puts SXPL in all 16 enc/dec blocks; `sds` keeps
  enc/dec on HG and applies SXPL only to the SDS core.
  `PYRAGATE_SXPL_FFN_SCOPE=full`（默认）让 16 个 enc/dec 块全走 SXPL；`sds` 则让 enc/dec 保留 HG。
- Production source for these components: [`reference/`](reference/README.md).
  生产版源码见 `reference/`。
- **Honest cost**: PL-X adds ~21% step time on the parent stack (4.34 M new params entering
  optimizer + group scan; the operator itself is only 1.64 ms/block). Default-on was a
  user decision, not a measured speed win. No end-to-end 20-step A/B has been run on it.
  **诚实代价**：PL-X 让父栈步速慢约 21%（434 万新参数进 optimizer + 分组扫描，算子本身仅 1.64 ms/块）。
  默认开是用户决定，不是实测提速；尚未跑端到端 20 步 A/B。

---

## 2c. Frequency representation: no FFT in the generation path | 频域表征：生成路径没有 FFT

EN: The backbone's frequency-domain **representation** uses DCT / WPT / LWT, **not FFT**:
- `SAKIKO_SPECTRUM_BACKEND` defaults to `wpt`; the `fft` branches in `fft_shared.py` and
  `freq_router.py` are opt-in fallbacks and are **not executed** by default.
- The formerly-FFT residual J19 was switched to 1-D DCT-II (`dct1_seq`) on 2026-12-11 at
  the user's request; `PYRAGATE_J19_SIGNAL=fft` restores the old path for A/B only.
- Spatial/time-band losses use wavelet (`wavelet_loss.py`) and DCT-WPT variants
  (`fsdtcwpt.py`, `dtcwpt_opt.py`).

中文：主干的频域**表征**用 DCT / WPT / LWT，**不用 FFT**：
- `SAKIKO_SPECTRUM_BACKEND` 默认 `wpt`；`fft_shared.py` / `freq_router.py` 里的 FFT 分支是显式
  回退路径，默认**不执行**。
- 原先用 FFT 的 J19 残差在 2026-12-11 按用户要求改成 1D DCT-II（`dct1_seq`）；
  `PYRAGATE_J19_SIGNAL=fft` 仅供 A/B 回滚。
- 空间/频带损失用小波（`wavelet_loss.py`）与 DCT-WPT 变体（`fsdtcwpt.py`、`dtcwpt_opt.py`）。

**One precise exception | 一个精确例外**: the *training objective* focal log-frequency loss
(`f_loss`, `reference/x0_fourier_band_loss.py`) computes a per-frame 2-D FFT of `x0_hat` vs
`x0`. That is a **loss term**, not a generation-path representation, and it is opt-in via
`--f-loss-weight`. So the accurate claim is: **the generation backbone has no FFT; the
optional frequency loss uses a 2-D FFT.** Saying "the project uses no FFT at all" would be
false. 焦点对数频率损失是**训练损失项**，不是生成路径；准确说法是"生成主干无 FFT，可选频率损失含
一个 2D FFT"。

---

## 3. Design Principles | 设计原则

| English | 中文 |
|---|---|
| Structured Propagation — account for spatial, temporal and functional relationships | 结构化传播——考虑空间、时间与功能关系 |
| Dual-Domain Interaction — spatial and functional computations cooperate | 双域交互——空间与功能计算相互协作 |
| Selective Computation — avoid dense global interaction when local/grouped suffices | 选择性计算——局部/分组够用时避免稠密全局交互 |
| Independent Learning — no FFN weight inheritance or distillation | 独立学习——不继承/蒸馏 FFN |
| Hardware-Aware — design for real GPU execution | 硬件感知——面向真实 GPU 设计 |

---

## 4. Research Directions | 研究方向

EN: Representation collapse prevention · Residual structure learning · Temporal state propagation ·
Matrix-free spatial operators · Separable spatiotemporal computation · Asynchronous execution ·
Double-buffered data pipelines · Hardware-aware kernel optimization · X3D runtime integration.

中文：表征坍缩防护 · 残差结构学习 · 时间状态传播 · 无显式矩阵空间算子 · 可分离时空计算 ·
异步执行 · 双缓冲数据流水线 · 硬件感知算子优化 · X3D 运行时集成。

---

## 5. Experimental Data | 真实实验数据

EN: All numbers below are extracted from real training/evaluation logs of the parent
HELIOS-X / SDS project — **not synthetic**. Raw JSON: [`data/training_series.json`](data/training_series.json),
[`data/eval_metrics.json`](data/eval_metrics.json). Extraction script: [`docs/make_data.py`](docs/make_data.py).

中文：以下数字全部来自父项目 HELIOS-X / SDS 的真实训练/评测日志，**非编造**。原始 JSON 见上方链接。

### 5.1 Training stability | 训练稳定性 (step 2570→2670, 100 steps)

![Training stability](assets/chart_training_stability.svg)

- EN: 0 OOM; 5 minor gnorm skips (16–20 vs threshold 15); gnorm otherwise 4.7–10.9; loss 1.5–1.9;
  effective updates 2390 → 2490 (no empty-step spinning). Steady **10–16 s/step** on one RX 7900 XT.
- 中文：0 次 OOM；5 次轻微 gnorm-skip（16–20，阈值 15），其余 4.7–10.9；loss 1.5–1.9；
  有效更新 2390→2490（无空转）。单张 7900 XT 稳态 **10–16 秒/步**。

![Step time](assets/chart_step_time.svg)

### 5.2 SPL Shadow telemetry | 旁挂遥测 (side-chain, not connected to backbone output)

![Shadow telemetry](assets/chart_shadow_telemetry.svg)

- EN: at step 2670 coupling ρ ≈ 1.004/1.013, effective rank 102, shadow loss 0.345, `upd=100`.
  Earlier pre-ACT run showed ρ ≈ 1.14/1.18, rank 64; ACT wiring targets this.
- 中文：step 2670 耦合 ρ≈1.004/1.013，有效秩 102，shadow loss 0.345，upd=100。
  此前未接 ACT 时 ρ≈1.14/1.18、秩 64；ACT 接线正是针对此问题。

### 5.3 Four noise-band evaluation | 四档噪声评测

![Four bands](assets/chart_eval_bands.svg)

| Step | PSNR | SSIM | FID | FVD |
|---|---|---|---|---|
| 2470 | 5.212 | 0.2532 | 525.7 | 0.0261 |
| 2570 | 6.948 | 0.2741 | 636.4 | 0.0157 |

EN: PSNR and SSIM improved, FID regressed — this is **not** a PASS. Full honest record including
negative results: [EXPERIMENTS.md](EXPERIMENTS.md).

中文：PSNR 与 SSIM 提升，FID 变差，**不是 PASS**；含负面结果的完整记录见 EXPERIMENTS.md。

### 5.4 Parent training optimizer A/B | 父训练栈优化器对照

EN: SXPL is optimizer-agnostic; these numbers document the parent stack that trains the
SXPL Shadow, for reproducibility only — not an SXPL claim. Native Adafactor 45.17 MB
optimizer state → 8-bit 16.81 MB (save 28.36 MB, 2.69x), 20-step rel_diff 0.0000 after
parameter alignment. A controlled 20-step A/B measured step-time **PARITY**
(26.31 s vs 26.36 s median, +0.2%) — 8-bit saves state without slowing training.
SCALE and SCALE+8bit hybrid were measured negative cost/benefit and are default-off.
The library's tuning knobs were audited: `min_8bit_size=4096` (library default) saves a
further 7% state vs 0; `stochastic_round_writeback` stays default-off (it breaks bit-equivalence
but can accumulate bf16 sub-interval updates). Raw JSON:
[`data/optimizer_state_ab.json`](data/optimizer_state_ab.json).
Full record: [CHANGELOG.md](CHANGELOG.md) / [ADAFACTOR8BIT_REPORT in parent project].

中文：SXPL 与优化器无关；以下仅为训练 SXPL 旁挂的父栈数据，供复现，非 SXPL 本身声明。
原生 Adafactor 45.17 MB → 8bit 16.81 MB（省 28.36 MB，2.69x），参数对齐后 20 步
rel_diff=0.0000。SCALE 与 SCALE+8bit 混合实测负收益，默认关闭。库的调优旋钮已逐项审计：
min_8bit_size=4096（库默认）比 0 再省 7% state；stochastic_round_writeback 默认关
（破坏逐位等价，但能让 bf16 亚间隔更新累积）。原始数据见 `data/optimizer_state_ab.json`，
完整记录见 CHANGELOG。

**2026-12-12 update — the optimizer now lives in its own repository | 优化器已独立成仓**

EN: The parent stack's optimizer runtime is no longer a component of this repo or of the
training tree: it ships as **SNOR** (*Native GPU Optimizer Runtime*) implementing the
**BLAPO** formula, at
[github.com/yanfei0725/SNOR-Native-GPU-Optimizer](https://github.com/yanfei0725/SNOR-Native-GPU-Optimizer)
and [huggingface.co/yanfei0725/SNOR-Native-GPU-Optimizer](https://huggingface.co/yanfei0725/SNOR-Native-GPU-Optimizer).
Measured on the real full-width backbone (**3,490,451,583 params**, RX 7900 XT, ROCm), only the
optimizer varying, same seed/shape/accum, interior-step median, two orders:

| Order | Native Adafactor | SNOR (BLAPO formula) | Speedup | Peak memory |
|---|---|---|---|---|
| 1 | 3.251 s/step | 1.632 s/step | **-49.8%** | 18.41 → 12.89 GB |
| 2 (clean) | 3.343 s/step | 1.741 s/step | **-47.9%** | 18.41 → 12.86 GB |

Loss trajectories align to 0.0002 max abs over 18 logged points, i.e. the speedup does not change
training behaviour. On the real **WAN2.2 TI2V-5B** teacher (5.0B params, real fwd+bwd, real
weights) the same single-variable A/B measured -81.3% / -79.8% over 24 steps, double order.
This repo keeps the SXPL method; optimizer engineering, native kernels, CUDA/HIP contracts and
raw A/B JSON live in SNOR.

中文：父栈优化器运行时不再属于本仓或训练树，已独立为 **SNOR**（Native GPU Optimizer Runtime），
实现 **BLAPO** 公式，见
[GitHub](https://github.com/yanfei0725/SNOR-Native-GPU-Optimizer) /
[HuggingFace](https://huggingface.co/yanfei0725/SNOR-Native-GPU-Optimizer)。
在真实满宽主干（**3,490,451,583 参数**，RX 7900 XT / ROCm）上，唯一变量为优化器，同
seed/shape/accum，取内部步中位数，双序实测：-49.8% / -47.9%，峰值显存 18.41 → 12.86~12.89 GB；
18 个记录点 loss 最大绝对差 0.0002，即加速不改变训练行为。在真实 **WAN2.2 TI2V-5B** 教师
（5.0B 参数、真实前后向、真实权重）上同口径 24 步双序实测 -81.3% / -79.8%。
本仓保留 SXPL 方法本身；优化器工程、原生 kernel、CUDA/HIP 数值契约与原始 A/B JSON 归 SNOR。

### 5.5 Frontier training objectives | 前沿训练目标（本仓库方法学重点）

EN: The parent stack ships several research-grade objectives. All are **default-on with
explicit rollback flags** (no silent enable). The headline result is a strict **20-step
single-variable A/B** on NSPH-V + focal log-frequency loss: identical checkpoint, seed,
data ledger, sigma sequence, micro-batch and accum; the **only** changed variable is the
loss objective. Sigma sequences were verified identical at all 11 logged points.

中文：父训练栈带若干研究级训练目标，全部**默认开且带显式回滚开关**（杜绝静默启用）。
核心结果是 NSPH-V + 焦点对数频率损失的**严格 20 步单变量 A/B**：同 ckpt、同 seed、同账本、
同 sigma 序列、同 micro-batch/accum，**唯一变量是 loss 目标**；11 个打点的 sigma 序列逐点核对一致。

| Objective | Mechanism | Measured effect | 机制 | 实测效果 |
|---|---|---|---|---|
| **NSPH-V** (Noise-Scaled Pseudo-Huber V-Loss) | scale `s(t)=sqrt(EMA[mean(v*²) | σ bin])` from **target only**, 8 bins decay .99; residual `r=(vθ−v*)/s`; Pseudo-Huber `δ²(√(1+(r/δ)²)−1)`, δ=1; noise weight `w(t)=clip(γ/(SNR+γ),.25,1)` | steady gnorm **8.556 vs 10.196 = −16.1%**; cos 0.7112 vs 0.7131 (parity); step time 11.06 vs 11.15 s (parity) | 按 σ 桶用 target 统计尺度、对归一化残差用 Pseudo-Huber、按 SNR 加权 | 稳态梯度范数降 16.1%，预测余弦/步速持平 |
| **f-loss** (Focal Log-Frequency, arXiv:2609.02748) | per-frame 2-D FFT of `x0_hat` vs `x0`; `L_f=Σ (1/max(σ,.1)²)·(e/max(e).detach())·log(1+e)`, `e=\|F_pred−F_target\|`, weight .1 | included in the A/B above; high-frequency structure emphasis | 对数频域焦点加权，强调高频结构 | 并入上述 A/B |
| **Soft-Min-SNR** | softens the low-noise weighting floor | part of the current recipe | 软化低噪区权重下界 | 当前配方组成 |
| **Skip/route auto-downgrade** | NAN-HALT + skip/route degrade on instability | 0 OOM / 0 NaN / 0 skipped in both A/B arms | 前向 NaN 清洗 + 异常自动降级 | 两臂均 0 异常 |

![Per-step grad norm A/B](assets/chart_loss_ab_gnorm_steps.svg)
![Steady-state A/B summary](assets/chart_loss_ab_steady.svg)
![Noise adaptation](assets/chart_loss_noise_adapt.svg)

**Honest boundaries | 诚实边界** (verbatim from the A/B data):
- Loss values are **not comparable across groups** — NSPH-V changes the metric definition,
  so "loss went down" is not a valid claim. Only gnorm/cos/step-time are comparable.
  loss 数值跨组不可比，不能宣称"loss 降了"。
- 20 steps is transient: it does **not** prove better final quality or convergence speed.
  20 步是瞬态，不证明最终质量或收敛速度更好。
- The gnorm reduction is causal (single variable) but its effect on final convergence is unproven.
  梯度范数下降是因果成立的，但对最终收敛的影响未证实。
- Raw data: [`data/nsp_hv_ab.json`](data/nsp_hv_ab.json). Figures regenerated from that file by
  [`docs/make_loss_ab_charts.py`](docs/make_loss_ab_charts.py) — no synthetic numbers.
  原始数据与可复现绘图脚本如上，无编造数值。

---

## 6. Current Status | 当前状态

EN: Experimental. SXPL has been wired into the parent backbone as a low-rank FFN replacement
(step-0 identity, parameter count cut 50.1% measured on the real training config, 2-step resume
smoke 0 OOM/0 NaN). A strict 20-step single-variable A/B on the new training objective
(NSPH-V + focal log-frequency loss) measured gradient norm -16.1% with prediction quality and
step time unchanged (`data/nsp_hv_ab.json`). **However** representation stability, generation
quality and generalization are **not yet established**: counterfactual text intervention still
shows ~0.77% response and the residual output gates remain near-zero after only 2 steps.
SXPL is **not** a validated drop-in replacement for feed-forward layers; long-run training and
human visual review are required before any quality claim.

中文：实验阶段。SXPL 已作为低秩 FFN 替换接入父训练主干（step0 恒等，真实配置参数实测砍半
50.1%，2 步续训冒烟 0 OOM/0 NaN）。新训练目标（NSPH-V + 焦点对数频率损失）的严格 20 步
唯一变量 A/B 实测梯度范数降 16.1%，预测质量与步速不变（`data/nsp_hv_ab.json`）。**但**
表征稳定性、生成质量与泛化能力**尚未验证**：文本反事实干预响应仍仅约 0.77%，且仅 2 步
训练后残差输出门仍接近零。**尚非**已验证的前馈层即插即用替代方案；宣告质量提升前仍需
长训与人工看图。

2026-12-11 update | 更新：
- Backbone is now 2,615,125,364 params (2.615B) at step 54; the HELIOS-X line max checkpoint is
  `backbone_step54.pt`. Sampled frames are still colored mosaic — **chain works, capability not learned**.
  主干现为 2,615,125,364 参数，最高 step54；采样首帧仍是彩色马赛克——链路通、能力未学到。
- FFN slot now has four additive components (§2b); PL-X default-on with a zero-init gate (measured
  step-0 `|PLX(x)|max=0`). 频域主干无 FFT（§2c）；J19 已 FFT→DCT。
- Three separate attempts to cut peak memory by removing intermediate tensors (FUSE, J19
  checkpoint, SDF coupling fusion) all measured **zero peak-memory gain**; the bottleneck is
  full-size activation co-residency, not any single intermediate. See `reference/` + parent handoff.
  三次"省中间张量"尝试实测均零收益；峰值来自全尺寸激活在线共存，非单个中间张量。
- Generation quality / flicker / identity / motion are **not validated**. 画质/闪烁/身份/运动均未验收。

2026-12-12/13 update — execution-path engineering (parent stack, not an SXPL quality claim) |
执行路径工程（父栈，非 SXPL 质量声明）：

- **A real bug in the operator basis**: `einsum("...kd,bk->...d")` silently dropped the batch
  dimension, so every sample shared one global `α` and "state selects the operator" never took
  effect per sample. Fixed to a per-batch contraction (`w_eff=einsum("bk,krd->brd")`), verified
  bit-identical against a per-sample reference (`diff=0`), rollback `PYRAGATE_NG_OPBASIS_LEGACY=1`.
  **Consequence to state honestly: the ~2000 steps already trained with this path had it inert.**
  End-to-end single-variable A/B on the same checkpoint: **5.628 → 3.197 s/step (-43.2%)**.
  算子基的 batch 对齐是真 bug（所有样本共用全局 α），修复后同 ckpt 端到端 5.628 → 3.197 s/step。
  必须诚实标注：此前约 2000 步训练中该路径实际失效。
- **Forward path 5.63 → 2.71 s** by removing materialised concatenations: SCOB joint three-way
  `cat` → three sliced projections summed (`joint.weight.chunk(3)`, -669 MB/layer, `diff=0.0078`),
  STR merge four-way `cat` → four sliced adds (`diff=0.0015`, but **measured zero speed gain** —
  2 GB saved does not become time), and dropping a redundant inter-layer `sanitize` pass
  (idempotent). Each has an explicit rollback flag.
- **Fusion pass measured, not assumed**: parallel-affine scan (`addcmul`, dead last-round `a`
  update removed), 4-direction stencil from 8 kernels to 1 pad + 4 views, and `addcmul` in
  place of `a*x+b` across block/ops/multirate. All-fused vs all-legacy: **2.279 → 2.260 s
  (-0.83%)**, cumulative **2.333 → 2.260 s (-3.1%)**. Bit-exactness is asserted as
  fused == legacy (`nextgen/tests/test_fusion_20261213.py`); the ~1e-7 gap to a serial reference
  is Hillis-Steele float reassociation and exists in legacy too.
- **Six-phase production profile** (3.49B, micro-batch 2, accum 1, ckpt_every 1): forward 496 ms,
  backward 1628 ms (**70.5%**), optimizer 193 ms, isara 7 ms, pipeline 8 ms = **2332 ms/step**,
  peak 14.53 GB. Backward is the only remaining big block; forward is exhausted.
- **`ckpt_every=2` is a silent spill, not an OOM**: peak 25.86 GB on a 19.98 GiB card, 18.7 s/step.
  Interleaved checkpointing is not physically free just because it fits the allocator.
- **Methodology warning worth carrying forward**: an apparent **8.7x slowdown** was first attributed
  to kernel-launch latency collapse (76.8 µs/launch x 272k launches ≈ 20.9 s, matching to the
  decimal). It was **host memory exhaustion** — with `available` 1.3–6.5 GB the same run took
  20.9–21.3 s/step; after freeing host memory, 2.343 s. Launch latency was the symptom, not the
  cause. A sustained 12 s bf16 matmul held 74–76 TFLOPS throughout, so there was no downclocking.
  8.7 倍变慢的真因是宿主内存枯竭，不是 launch 延迟；launch 延迟只是症状（三态对照 + 持续压测证伪）。
- Also fixed: 3-D positional encoding had no `sin/cos` (linear ramp only) — first-step amp
  0.288 → 0.476 on the same checkpoint; gradient accumulation re-sampled nothing for `accum>1`
  (accum=1 2.391 s vs accum=2 8.738 s, both paths now verified).

---

## 7. Repository Governance | 仓库治理（从第一个 Commit 起）

EN: (1) Authors & contributors — [AUTHORS](AUTHORS), append-only attribution;
(2) Architecture change log — [CHANGELOG.md](CHANGELOG.md), date/reason/experiment;
(3) Immutable releases — [RELEASE_POLICY.md](RELEASE_POLICY.md), fixes are new versions;
(4) Experiment provenance — [EXPERIMENTS.md](EXPERIMENTS.md), real SHA-256 hashes;
(5) Prior-art attribution — [NOTICE.md](NOTICE.md).

中文：(1) 作者与贡献者；(2) 架构变更记录（日期/原因/实验）；(3) 不可覆盖 Release，修正发新版本；
(4) 实验溯源（真实 SHA-256）；(5) 既有技术与论文归属。

---

## 8. Quick Start | 快速开始

```bash
pip install torch
python examples/minimal_example.py
```

EN: verified output `output=(2,2,4,4,64) grad_ok=True step0_max_delta=0.000000 params=26,963`;
no parent-project dependency, no checkpoint or file I/O.

中文：实测输出如上；不依赖父项目，不读写 ckpt。

---

## 9. Figures | 图片清单

| Figure | Description | 说明 |
|---|---|---|
| [architecture.svg](assets/architecture.svg) | Original architecture diagram | 原创架构图 |
| [chart_dataflow.svg](assets/chart_dataflow.svg) | Dual-domain dataflow | 双域数据流 |
| [chart_training_stability.svg](assets/chart_training_stability.svg) | Loss / gnorm from real logs | 真实 loss/gnorm |
| [chart_shadow_telemetry.svg](assets/chart_shadow_telemetry.svg) | Shadow rank / rho | 旁挂秩/耦合 |
| [chart_eval_bands.svg](assets/chart_eval_bands.svg) | Four noise-band PSNR | 四档 PSNR |
| [chart_step_time.svg](assets/chart_step_time.svg) | Measured step time | 实测步速 |
| [chart_ab_gnorm.svg](assets/chart_ab_gnorm.svg) | 20-step A/B: gradient norm, new objective vs rollback | 20 步 A/B 梯度范数对比 |
| [chart_noise_adaptation.svg](assets/chart_noise_adaptation.svg) | SNR weight and Pseudo-Huber at high vs low noise | 高低噪声下 SNR 权重与 Huber 值 |
| [chart_loss_ab_gnorm_steps.svg](assets/chart_loss_ab_gnorm_steps.svg) | Per-step gnorm A/B over 11 real logged points | 11 个真实打点的逐步梯度范数 A/B |
| [chart_loss_ab_steady.svg](assets/chart_loss_ab_steady.svg) | Steady-state gnorm / cos / step-time comparison | 稳态梯度范数/余弦/步速对照 |
| [chart_loss_noise_adapt.svg](assets/chart_loss_noise_adapt.svg) | Noise-adaptive w(t) and Huber at σ=0.899 vs 0.200 | 高低噪声下自适应权重与 Huber 值 |

All three new figures are generated from [`data/nsp_hv_ab.json`](data/nsp_hv_ab.json) by
[`docs/make_loss_ab_charts.py`](docs/make_loss_ab_charts.py); no synthetic values.
三张新图均由真实数据脚本生成，无编造数值。

---

## 11. Source Layout | 源码布局

- `src/` — the runnable, self-contained SXPL library (imported by selftests and the minimal example).
  可运行的自包含 SXPL 库（selftest 与最小示例从此处导入）。
- [`reference/`](reference/README.md) — verbatim production-tree files with SHA-256 verified on copy:
  `dpl_production.py` (= production `dpl.py`, the `DPLCore` counterpart of `src/sxpl_core.py`),
  `multi_core.py`, `plx.py`, `x0_fourier_band_loss.py`. **Reference only — not imported by `src/`.**
  生产树原样对照文件（复制时校验 SHA-256），仅供阅读，不被 `src/` 导入。

---

## 10. License | 许可证

EN: [Apache License 2.0](LICENSE) — permissive like MIT, with an explicit patent grant.
中文：[Apache License 2.0](LICENSE)——与 MIT 类似的宽松许可，另含明确专利授权。
Prior-art attribution | 既有技术归属: [NOTICE.md](NOTICE.md).
