# Experiments | 关键实验记录

Configs, logs and SHA-256 hashes. All hashes below are **real values** measured on 2026-12-08
from the parent HELIOS-X / SDS project (local path omitted). No synthetic values.

配置、日志与 SHA-256。以下哈希均为 2026-12-08 实测真实值，来自父项目；无虚构值。

---

## EXP-20261208-01 — Core forward/backward + step-0 identity

- **What | 内容**: `python examples/minimal_example.py` — SXPLCore [B,F,H,W,D] forward,
  backward, step-0 identity assertion.
- **Result | 结果**: **PASS** — `output=(2,2,4,4,64)`, `grad_ok=True`,
  `step0_max_delta=0.000000`, `params=26,963`.
- **Reproduce | 复现**: `pip install torch && python examples/minimal_example.py`
- **Source hashes (SHA-256) | 源码哈希**:

| File | SHA-256 (source at 2026-12-08, pre-SXPL-rename) |
|---|---|
| `model/dpl.py` → `src/sxpl_core.py` | `de7b256f7954c24e9c78df052c614b13177486341418f82076e62c3bb512f72f` |
| `tools/selftest_dpl_core.py` → `src/selftest_sxpl_core.py` | `99e7a81e2a54dea9e382927168607fe53f30c419765bd0f1049c37b7a48c3ad9` |

> Note: the repository files are the SXPL-renamed versions of these sources; hashes identify the
> exact experimental source measured in the parent project. 仓库文件为改名后版本，以上哈希标识
> 父项目中被测的原始源码。

---

## EXP-20261208-02 — Side-chain learning alongside parent training

- **What | 内容**: SXPL Shadow side-chain learns alongside the HELIOS-X / SDS backbone
  (step 2570 → 2670, 100 steps), **not connected to backbone output**.
  旁挂随主线一起学习，不进正式输出。
- **Config | 配置**: `--model 4b5sds`, micro_batch=2, accum=2, mem_frac=0.96,
  native allocator (expandable_segments off), full attention + Triton FA2,
  `--dpl-shadow` (SXPL shadow), ACT on, Min-SNR γ=5.0, iSARA=0.2.
- **Log | 日志**: `logs/chain_to2670.log` in the parent project (not shipped: contains local paths).
  父项目日志（未随仓库发布：含本地路径）。
- **Result | 结果**: **PASS (no OOM, no divergence)** — 0 OOM; 5 minor gnorm skips
  (16–20 vs threshold 15); steady 10–16 s/step; loss 1.93 → 1.77; `applied` 2390 → 2490
  (full updates, no empty-step spinning).
- **Checkpoint hashes (SHA-256) | Checkpoint 哈希**:

| Artifact | SHA-256 | Size |
|---|---|---|
| `backbone_step2670.pt` | `ea5f281b5492b1916a27af54fc7ab3c935deb5c7e8f5f0a4230addac74b548e1` | 7.4 GB |
| `backbone_step2670.pt.dpl_shadow.pt` (SXPL shadow) | `314bc2fe0f4a1676fb94d09c1cd861aa1a2e3de7312f9bc29c2c542e49b443ab` | 337 MB |

> Checkpoints are **not** shipped in this repository (size/privacy). Hashes are provided so the
> exact artifacts can be verified. Checkpoint 不随仓库发布（体积/隐私），仅提供哈希供核验。

---

## EXP-20261208-03 — ACT anti-collapse telemetry

- **What | 内容**: coupling magnitude ρ and effective rank tracked during EXP-02.
- **Result | 结果**: at step 2600 `rho≈1.004/1.009`, effective rank 647,
  SXPL shadow `loss=0.265`, `upd=30` — side-chain updated every step with bounded coupling.
  Earlier run (pre-ACT wiring) showed `rho≈1.14/1.18`, rank 64; ACT wiring in `sxpl_act.py`
  addresses this and is under continued evaluation.
- **Status**: ongoing; not yet a validated cure for collapse.
  进行中；尚未构成已验证的坍缩解决方案。

---

## Source file hashes | 源码文件哈希（实验时点 2026-12-08）

| Parent file | SHA-256 |
|---|---|
| `model/dpl.py` | `de7b256f7954c24e9c78df052c614b13177486341418f82076e62c3bb512f72f` |
| `model/dpl_act.py` | `5fbca99a1f1f2ae1defd7eb96693c3423d31402580235cf8ef0040393304482b` |
| `model/dpl_x.py` | `120b57679c8cd9a82405f6064de77e36dd3a59760fd28c32d009d9fcfb051744` |
| `model/dpl_x_kernels.py` | `3197ffa3c6786f3bf5ff3545c4e135b6f7525a4002c75c568882546bd2b8ba4e` |
| `model/dpl_shadow.py` | `086d4ea83733d0c0e244a0551b04483ab4b5e1535fccf32bdce43d59dacb8ff7` |
| `model/dpl_fused_linear.py` | `eefadf7a53f397ad7800284fe78499e046c1bf99e01cde8147a45b4fdabddb44` |
| `tools/dpl_shadow_train.py` | `48990f0c9a60d40a92a844e559cd9f9a96d5602a87dd6b9140d4c333a8e120a5` |
| `tools/selftest_dpl_core.py` | `99e7a81e2a54dea9e382927168607fe53f30c419765bd0f1049c37b7a48c3ad9` |
| `tools/selftest_dpl_act.py` | `9e5e51d54e7763278cbe594979ea0fd071a76dea016cc39fba506e01452d59f9` |
| `tools/selftest_dpl_shadow.py` | `4051686291f4892de89bbcbf3340866c17a915a74c83b45c1211627ae061f775` |
| `tools/selftest_dpl_x.py` | `de97df210e16dda29bfc8d94ab0e38d3d54e6993ac4dea1ecddedcea1f5d00d4` |

## EXP-20261211-01 — Frontier-loss figures + production reference snapshot

- **What | 内容**: regenerate three loss A/B figures from the real `data/nsp_hv_ab.json`
  (no synthetic values) and snapshot production-tree FFN / loss source files as SHA-256-verified
  reference copies. 用真实 A/B 数据重绘三张 loss 图，并把生产树 FFN/loss 源码按哈希快照为对照副本。
- **Result | 结果**: **PASS** — three SVGs generated and XML-validated; four reference `.py`
  files copied with source hashes listed below; `src/` library untouched, selftests still valid.
- **Reproduce | 复现**: `python docs/make_loss_ab_charts.py` (regenerates the three figures).
- **Source hashes (SHA-256, verified at copy time 2026-12-11) | 复制时校验**:

| File | SHA-256 |
|---|---|
| `reference/dpl_production.py` (= prod `model/dpl.py`) | `5691d6b956864da46ae4b554d4b6e2cfd5b4e223d6caf82eddc6cb8246a6eb8f` |
| `reference/multi_core.py` | `9ac8574f545233ffbb8b653591ba82b460f7226aaa716052b8255bed44258f8a` |
| `reference/plx.py` | `408a3cfe4070cf35f39ecf0ca05700cf47bbdb5bee93c5e3d3d57319858ad1d2` |
| `reference/x0_fourier_band_loss.py` | `bc587e7d247ff380bcd95f764fd9f0ab400530cef83323510fdb10e3de2933e9` |
| `data/nsp_hv_ab.json` (figure source) | `10c51563714de932b9349dff82269bde2f35cccd2a5f67d9e5749945718803ef` |

## EXP-20261212-01 — Optimizer extracted to SNOR + execution-path A/B (parent stack)

- **What | 内容**: two things measured on the real 3.49B full-width backbone, both with the
  optimizer / execution path as the **only** variable (same checkpoint, seed, shape, micro-batch,
  accum, sigma sequence; interior-step median; two orders).
  在真实 3.49B 满宽主干上两项实测，唯一变量分别为优化器与执行路径。
- **Part A — optimizer**: native `torch.optim.Adafactor` vs SNOR (BLAPO formula).

  | Order | Adafactor | SNOR (BLAPO) | Delta | Peak |
  |---|---|---|---|---|
  | 1 | 3.251 s/step | 1.632 s/step | -49.8% | 18.41 → 12.89 GB |
  | 2 (clean) | 3.343 s/step | 1.741 s/step | -47.9% | 18.41 → 12.86 GB |

  Loss max abs difference 0.0002 over 18 logged points. Real WAN2.2 TI2V-5B teacher (5.0B params,
  real fwd+bwd, 24 steps, double order): -81.3% / -79.8%. The optimizer now ships as its own
  repository — [GitHub](https://github.com/yanfei0725/SNOR-Native-GPU-Optimizer) /
  [HuggingFace](https://huggingface.co/yanfei0725/SNOR-Native-GPU-Optimizer). Raw JSON lives there
  (`data/ab_blapo_final_20261212.json`, `data/ab_wan22_5b_teacher_20261212.json`).
  优化器：满宽 -49.8%/-47.9%，5B 教师 -81.3%/-79.8%；已独立成仓，原始 JSON 随之迁出。
- **Part B — execution path**: operator-basis batch alignment bug fix, `cat` removal, fusion pass.
  End-to-end same-checkpoint A/B, single variable at a time:
  `5.628` (legacy opbasis, buggy) → `3.197` (per-batch opbasis, `diff=0` vs per-sample reference,
  **-43.2%**) → `2.721` (SCOB joint cat → sliced projections, -14.9%) → `2.731` (STR merge cat →
  sliced adds, **~0, no speed gain**) → `2.705` (inter-layer sanitize dedup, -1%).
  Then the fusion pass: all-legacy `2.279` → all-fused `2.260` s/step (**-0.83%**), cumulative
  `2.333 → 2.260` (**-3.1%**). Fusion correctness is asserted as **fused == legacy bit-exactly**.
  执行路径：5.628 → 3.197（opbasis per-batch，-43.2%）→ 2.721（SCOB）→ 2.731（STR，零收益）
  → 2.705（sanitize 去重）；融合 pass 再 -0.83%，累计 2.333 → 2.260（-3.1%），判据逐位相等。
- **Part C — production profile** (3.49B, mb=2, accum=1, ckpt_every=1, six phases timed with
  `perf_counter` + `synchronize`, no `torch.profiler`): forward 496 ms, backward 1628 ms (70.5%),
  optimizer 193 ms, isara 7 ms, pipeline 8 ms = **2332 ms/step**, peak 14.53 GB.
  `ckpt_every=2` peaks at 25.86 GB on a 19.98 GiB card and runs 18.7 s/step — a **silent spill**,
  not an OOM. `torch.profiler` device_us was separately shown unusable here: view ops
  (detach/t/transpose/as_strided) each report a ~31 µs floor, inflating the table ~4x.
  六阶段分解 2332 ms/step、峰值 14.53 GB；ckpt_every=2 是静默 spill；profiler device_us 不可用。
- **Negative / correction | 负面与纠正**: an apparent 8.7x slowdown was first attributed to
  kernel-launch latency (76.8 µs x 272k launches ≈ 20.9 s, matching exactly) and then **disproved**
  by three-state control + a sustained 12 s bf16 matmul at 74–76 TFLOPS: the cause is host memory
  exhaustion (`available` 1.3–6.5 GB → 20.9–21.3 s; after freeing, 2.343 s). Also measured zero
  gain from interleaved checkpointing at gpu-frac 0.86/0.90/0.95 (all OOM, 17.94–19.98 GB).
  8.7 倍变慢曾误判为 launch 延迟，已被三态对照与持续压测证伪，真因是宿主内存枯竭。

---

## Negative results | 负面结果（如实记录）

- Triton folding of DWConv→out Linear: measured **13.4× slower** than native MIOpen/hipBLAS
  (80.6 ms vs 6.0 ms) on the current RDNA3 GPU — not wired into production forward.
  DWConv→out 的 Triton 融合实测慢 13.4 倍，未接正式前向。
- Group_map→einsum→group_out fusion: einsum is only ~5% of the chain; no benefit from fusion.
  einsum 仅占 5%，融合无收益。
- BSA sparse attention: negative wall-clock on this GPU; parent project uses full attention +
  Triton FA2. SXPL does not depend on either.
- **Three independent attempts to cut peak memory by removing intermediate tensors all
  measured ZERO peak gain**: (1) J19 gate/detail in-place fusion 1002.8→1002.8 MiB;
  (2) J19 local checkpoint moved peak to backward (866.8 forward / 914.6 backward vs 898.8
  baseline); (3) SDF coupling `addcmul_` fusion 673.4→673.7 MiB (gradients still equivalent:
  7.45e-09 on x, 7.63e-06 on params). Conclusion: peak comes from full-size activation
  co-residency + allocator, not any single intermediate tensor. Do not re-run this class of
  optimization without a custom kernel. 三次"省中间张量"优化均零收益，峰值来自全尺寸激活共存。
- **PL-X non-zero-start (found and fixed before wiring)**: raw `PLXBlock` output had
  `||PLX(x)-x||/||x|| = 1.0` and damping ≈0.496 — wiring it as-is would have overwritten two
  backbone blocks with noise and destroyed the step50 checkpoint. A `tanh(out_gate)` zero-init
  gate was added; measured step-0 `|PLX(x)|max=0.0`, rollback gate restored non-identity 0.044.
  PL-X 原实现非零起步，直接接会毁 ckpt；已加零起步门修复。
