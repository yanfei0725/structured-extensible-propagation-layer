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

## Negative results | 负面结果（如实记录）

- Triton folding of DWConv→out Linear: measured **13.4× slower** than native MIOpen/hipBLAS
  (80.6 ms vs 6.0 ms) on the current RDNA3 GPU — not wired into production forward.
  DWConv→out 的 Triton 融合实测慢 13.4 倍，未接正式前向。
- Group_map→einsum→group_out fusion: einsum is only ~5% of the chain; no benefit from fusion.
  einsum 仅占 5%，融合无收益。
- BSA sparse attention: negative wall-clock on this GPU; parent project uses full attention +
  Triton FA2. SXPL does not depend on either.
