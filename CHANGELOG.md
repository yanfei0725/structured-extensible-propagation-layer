# Changelog | 架构变更记录

Every architectural change records **date / reason / corresponding experiment**.
每次架构变更记录**日期 / 原因 / 对应实验**。Append-only; never rewrite released history.

---

## [Unreleased] — work in progress

### 2026-12-11 — FFN-slot documentation, frequency clarification, frontier-loss figures, production reference

- **Docs (README §2b)**: documented the four additive FFN-slot components in the production
  backbone — SXPL/DPLCore (6.425 M/block), SwiGLU low-rank backfill (+18.87 M, all 16 blocks),
  ParallelMultiCore (every 4 blocks), PL-X four components (every 8 blocks, default-on with
  zero-init gate since this date), plus R2 joint J15/18/19/23 (every 4 blocks). Each has an
  explicit rollback switch. Rationale recorded honestly: SXPL is same-dimensional propagation
  with `no_ffn_expansion`, so the 4× FFN's feed-forward capacity had to be backfilled.
  README §2b 记录生产主干 FFN 槽位的四个叠加组件及各自回滚开关，并诚实说明回填动因。
- **Docs (README §2c)**: clarified the frequency claim — the generation backbone uses
  DCT / WPT / LWT (`SAKIKO_SPECTRUM_BACKEND=wpt` default), J19 was switched FFT→DCT, and the
  `fft` branches are opt-in fallbacks. One precise exception: the optional **f-loss training
  objective** computes a per-frame 2-D FFT; claiming "no FFT anywhere" would be false.
  频域口径澄清：生成主干无 FFT，可选 f-loss 训练目标含一个 2D FFT，精确区分两者。
- **PL-X wiring (parent stack)**: `PYRAGATE_PLX_EVERY` default 0→8 after discovering the
  `plx.py` docstring said "default on" while `sakiko.py` defaulted off. Found that PL-X is
  *not* zero-start (`||PLX(x)-x||/||x||=1.0`), so a `tanh(out_gate)` zero-init gate was added
  before enabling: measured step-0 `|PLX(x)|max=0.0`, gate grad 8.7e-05 (learnable),
  rollback `PYRAGATE_PLX_ZEROSTART=0`. Known cost: ~21% slower steps, no end-to-end A/B yet.
  发现 PL-X 非零起步会破坏 ckpt，加零起步门后接入；已知慢 21%，无端到端 A/B。
- **Figures**: added `docs/make_loss_ab_charts.py` + three SVG charts generated **only** from
  the real `data/nsp_hv_ab.json` (per-step gnorm A/B, steady-state summary, noise adaptation).
  Added README §5.5 "Frontier training objectives" with the strict 20-step A/B numbers and the
  verbatim honest boundaries (loss values not cross-comparable; 20 steps is transient).
  新增可复现绘图脚本与三张真实数据图；前沿训练目标章节保留原样诚实边界。
- **`reference/`**: SHA-256-verified verbatim copies of production `dpl.py` (→
  `dpl_production.py`), `multi_core.py`, `plx.py`, `x0_fourier_band_loss.py`, with a mapping
  README. Reference only; `src/` untouched so the runnable library and its selftests stay valid.
  生产树源码原样对照副本（校验哈希），仅参考；`src/` 未改动，库与自测保持可用。
- **No architecture claim**: three separate attempts (FUSE, J19 checkpoint, SDF coupling
  fusion) all measured zero peak-memory gain; generation quality remains unvalidated
  (step54, mosaic frames). This commit is documentation/provenance, not a quality claim.
  本次为文档与溯源更新，不宣称架构收益或生成质量。

### 2026-12-09 — SXPL replaces backbone FFN + NSPH-V objective (parent stack; SXPL core unchanged)

- **SXPL as FFN replacement**: the parent backbone's HG-ConvGLU FFN slots were replaced by
  `_SXPLFFN` (wraps the same SXPL/DPL core, `needs_grid=True`, step-0 identity via zero-init
  output). Four full-rank `[D,D]` projections in the core were refactored to low-rank
  `[D,r]->[r,D]` (r=128), keeping step-0 identity and cutting activation memory.
  Measured on the real training config: 3.521B -> 1.758B params (-50.1%); a 2-step resume
  smoke from the prior checkpoint ran 0 OOM / 0 NaN at 16.1-16.5 GB peak. Default-on with
  rollback switches (`--no-sxpl-ffn`, scope, out-rank, checkpoint).
  SXPL 低秩替换主干 FFN：参数实测砍半，2 步续训冒烟 0 OOM，默认开+多层回滚。
- **NSPH-V loss + f-loss**: unified objective = scale-normalized target (target-only EMA,
  8 sigma bins) -> Pseudo-Huber -> bounded SNR weight; plus focal log-frequency loss
  (arXiv:2609.02748 Eq.3) on x0-hat per frame. No parameterization switch (kept v-pred).
  Strict 20-step single-variable A/B (identical sigma sequence, 11 log points, median of 9):
  gnorm 10.196 -> 8.556 (-16.1%), cos 0.7131 -> 0.7112 (not degraded), step time parity
  (11.15s -> 11.06s), peak memory unchanged, 0 OOM/NaN/skipped in both. Loss values are
  NOT cross-comparable (different metric); 20 steps does not prove final quality.
  Full data: `data/nsp_hv_ab.json`; figures (same Constructivist style, bilingual):
  `assets/chart_ab_gnorm.svg`, `assets/chart_noise_adaptation.svg`.
  NSPH-V + f-loss：严格 20 步唯一变量 A/B，梯度下降 16%、预测未退化、步速显存无代价；
  收益（画质/语义）未证实，需长训与看图。
- **Semantic status (honest)**: counterfactual test (change text only) at step2877 still shows
  ~0.77% response; the low-rank output gates of SXPL FFN are near-zero after 2 steps
  (max weight ~2.4e-7), i.e. the residual path has not opened yet. Not a claim that semantics
  are solved. 语义未通，输出门 2 步尚未学开，需长训再测。

### 2026-12-09 — Adafactor8Bit library tuning audit (parent stack, no SXPL change)

- Audited all tuning knobs in `adafactor8bit` 0.4.6 against source + real measurement.
  Enabled the library default `min_8bit_size=4096` (was hardcoded 0): measured state
  28784B → 26752B (-7.06%) across 6 mixed shapes; small tensors <4096 elements cost
  more metadata than they save. Resume from old 8bit ckpt verified PASS (2 steps, 0 skips).
  审计库全部调优旋钮；启用库默认 min_8bit_size=4096（state 省 7%），旧 ckpt 恢复冒烟 PASS。
- `stochastic_round_writeback` kept **default-off** but documented: bf16 tiny-update test
  showed SR=off leaves params exactly unchanged (0/4096 after 50 steps) while SR=on
  accumulates (2974/4096); SR=on breaks bit-equivalence (~0.7% rel_diff) so it is an
  explicit experiment switch `PYRAGATE_A8BIT_SR=1`, not a default.
  随机舍入写回默认关（破坏逐位等价），但实测揭示 bf16 舍入会吃掉小更新；作为实验开关保留。
- Library semantic grouping (`build_param_groups`) intentionally NOT used: it would
  override the project's own optimizer groups that were carefully fixed.
  库语义分组刻意不启用（会覆盖本项目已修复的优化器分组）。
- Launcher now explicitly propagates all three switches (default-on, no silent skip) and
  logs actual state. 启动器显式透传三项开关并打印状态。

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
