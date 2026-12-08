# Changelog | 架构变更记录

Every architectural change records **date / reason / corresponding experiment**.
每次架构变更记录**日期 / 原因 / 对应实验**。Append-only; never rewrite released history.

---

## [Unreleased] — work in progress

### 2026-12-09 — optimizer & audit data (no SXPL architecture change)

- **Data**: `data/optimizer_state_ab.json` — measured optimizer-state sizes and numerical
  equivalence from the parent training stack that trains SXPL Shadow. Native Adafactor
  45.17 MB → Adafactor8Bit 16.81 MB (save 28.36 MB, 2.69x); 20-step rel_diff 0.0000 after
  parameter alignment. SCALE (10.95 MB) and SCALE+8bit hybrid (285.66 MB) were measured
  negative cost/benefit and are default-off. A 20-step controlled A/B measured step-time
  PARITY (26.31 s native vs 26.36 s 8-bit median, +0.2%) — 8-bit saves state with no
  slowdown; the earlier 17.45 s single-sample suspicion was sampling noise.
  All real values, no synthetic numbers.
  新增优化器 state、数值等价与 20 步步速对照真实数据；8bit 步速实测持平（此前单点怀疑已证伪）；
  SCALE 与混合方案实测负收益，默认关闭。
- **Dead-parameter audit (parent)**: criterion corrected from "all-zero" to "nonzero weights
  yet exactly unchanged across 245 real steps"; 345 tensors / 111.4 M params. The earlier
  "645 tensors frozen by eps2" finding was **withdrawn** after real-step measurement showed
  they all move (Adafactor relative step grows as RMS shrinks).
  死参数口径更正；"645 张量被 eps2 钳死"结论实测证伪并撤销。
- **Note**: these are parent-training-stack observations, not claims about SXPL itself
  (SXPL is optimizer-agnostic). Included for full reproducibility/provenance.
  这些是父训练栈观测，不是对 SXPL 本身的声明（SXPL 与优化器无关）。

### 2026-12-09 — documentation & license update (no architecture change)

- **License**: CC BY 4.0 → **Apache License 2.0** (permissive like MIT, with explicit patent
  grant). Reason: user preference for the MIT-like permissive license used across ML code.
  许可证改为 Apache 2.0（与 MIT 类似的宽松许可，含专利授权）。
- **Figures**: added 5 SVG charts generated from **real** logs — dataflow, training stability
  (loss/gnorm), shadow telemetry (rank/ρ), four noise-band PSNR, measured step time.
  Charts and their source JSON are reproducible via `docs/make_charts.py` / `docs/make_data.py`.
  新增 5 张由真实日志生成的 SVG 图表（数据流、训练稳定性、旁挂遥测、四档评测、步速）。
- **Data**: `data/training_series.json` and `data/eval_metrics.json` extracted from the parent
  HELIOS-X / SDS logs; no synthetic values. 新增真实数据 JSON，非编造。
- **README**: kept bilingual mixed layout (English first, Chinese immediately after each item)
  per user request; added figures/data/governance sections. 保持双语混排、英文在前。
- **Measured step time (2026-12-09)**: first step 50.19 s (cold compile), steady 10–16 s/step.
  实测步速：首步 50.19 秒，稳态 10–16 秒/步。

## v0.1.0 — 2026-12-08 — Initial research release

**Reason | 原因**: Establish priority and a verifiable provenance trail for the structured
propagation architecture from the very first commit.
从第一个 Commit 起为该结构化传播架构建立原创时间线与可核验的来源记录。

**Name history | 命名沿革** (all on 2026-12-08):
1. **DPL — Dual-Domain Propagation Layer** (双域传播层) — original working name.
2. **SPL — Structured Propagation Layer** (结构化传播层) — renamed to emphasize structured
   propagation rather than the count of domains.
3. **SXPL — Structured eXtensible Propagation Layer** (结构化可扩展传播层) — final name.
   The `X` (eXtensible) makes explicit that propagation domains are pluggable/extensible;
   `Layer` states it is a neural-network computation layer, not a standalone generative model.

命名沿革（均为 2026-12-08）：DPL（双域传播层，最初工作名）→ SPL（结构化传播层，强调结构化传播
而非域的数量）→ **SXPL（结构化可扩展传播层，最终定名）**。X 强调传播域可插拔扩展；Layer 明确
其为神经网络计算层而非独立生成模型。

All public identifiers in this repository use SXPL; former names are retained only for provenance.
本仓库所有公开标识符均为 SXPL，旧名仅在此保留溯源。

**Corresponding experiments | 对应实验** (see [EXPERIMENTS.md](EXPERIMENTS.md)):
- `EXP-20261208-01`: core forward/backward + step-0 identity selftest (CPU) — **PASS**.
- `EXP-20261208-02`: SXPL Shadow side-chain learning alongside parent training,
  step 2570 → 2670 in HELIOS-X / SDS — 100 steps, 0 OOM, 5 minor gnorm skips.
- `EXP-20261208-03`: ACT anti-collapse telemetry (rho / effective rank) from the above run.

**Core modules at v0.1.0 | 首发核心模块**:
- `sxpl_core.py` — SXPLConfig, SpatialRipple, FunctionalRipple, CrossDomainCoupling,
  StateUpdate, SXPLCore.
- `sxpl_act.py` — ACT anti-collapse objectives (VICReg / SIGReg / orthogonality / trust region).
- `sxpl_shadow.py` — side-chain learner, not connected to backbone output.
- `sxpl_x.py`, `sxpl_x_kernels.py` — extended structured operators (separable stencil,
  selective temporal SSM, matrix-free propagation) — research prototypes.
- `sxpl_fused_linear.py` — linear folding prototype (not wired into production forward).

**Known limitations | 已知限制**:
- Representation stability and generalization are not yet fully validated; SXPL is not a
  verified drop-in FFN replacement.
- Some extended operators were measured to be slower than native kernels on the current GPU;
  see EXPERIMENTS.md. Research prototypes are labelled as such.
