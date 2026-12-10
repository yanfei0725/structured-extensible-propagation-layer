# Production Reference | 生产树对照源码

These files are **verbatim copies** from the live training tree
`K:/ai/_engines/_bridge/pyragate/model/` (SHA-256 verified at copy time).
They are **reference only** — the runnable library lives in `src/` and its
selftests import from there. Do not import these from `src/`.

本目录是从生产训练树原样复制的文件（复制时 SHA-256 校验一致），**仅供对照**。
可运行库在 `src/`，selftest 也从那里导入。不要从 `src/` 引用本目录。

| File | Production source | Relation to `src/` | 与库版的关系 |
|---|---|---|---|
| `dpl_production.py` | `model/dpl.py` | Production counterpart of `src/sxpl_core.py`: `DPLConfig`↔`SXPLConfig`, `DPLCore`↔`SXPLCore`, same four-part structure. Adds ACT coupling warmup, bounded-norm state update (the `LayerNorm→Bounded` fix), and low-rank output projection. | `src/sxpl_core.py` 的生产对照：`DPLConfig`↔`SXPLConfig`、`DPLCore`↔`SXPLCore`，四段结构相同；生产版额外含 ACT 耦合 warmup、有界归一化状态更新（`LayerNorm→Bounded` 修复）与低秩输出投影。 |
| `multi_core.py` | `model/multi_core.py` | The parallel multi-core unit (`H' = H + W_o[αA(H)+βB(H)+γC(H)]`). One of the FFN capacity backfill components in the production backbone. | 论文三核并行单元，生产主干 FFN 容量回填组件之一。 |
| `plx.py` | `model/plx.py` | PL-X four-component side branch (multi-rate state / cross-depth memory / adaptive damping / rank expansion). Default-on with zero-init output gate since 2026-12-11; see main README §FFN. | PL-X 四组件旁挂；2026-12-11 起默认开且带零起步输出门，见主 README 的 FFN 章节。 |
| `x0_fourier_band_loss.py` | `model/x0_fourier_band_loss.py` | The **focal log-frequency loss** used as a training objective (`focal_logfreq_loss`). This is the one place a 2D FFT appears — it is a loss term, not a generation-path representation. See main README §Frequency. | 焦点对数频率损失（`focal_logfreq_loss`）的实现；这是全项目唯一用到 2D FFT 的地方，且是训练损失项，不是生成路径表征。见主 README 频域章节。 |

Snapshot: 2026-12-11. Production model is 2,615,125,364 params (2.615B),
enc 8 + SDS dual-chain core 12 + dec 8, dim 3072.
