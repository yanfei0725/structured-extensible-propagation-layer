# SXPL Mathematical Definition | SXPL 数学定义

Notation | 记号：input state `Q ∈ ℝ^(B×N×D)` on a spatiotemporal grid `(F,H,W)` with `N=F·H·W`.

---

## 1. Spatial Ripple | 空间涟漪

```
P_s = Out_s( DWConv3D_{k=3}( reshape(Q → [B,D,F,H,W]) ) ) ⊙ M
```
`DWConv3D` is depthwise (groups = D); `Out_s` is a same-dimension linear, zero-initialized.
`M` is an optional space mask controlling valid range only (does not reduce FLOPs).

`DWConv3D` 为逐通道（groups=D）；`Out_s` 为同维度线性，零初始化；`M` 可选，只控制有效范围。

## 2. Functional Ripple | 功能涟漪

```
Z    = reshape(GroupMap(Q), [B,N,G,d_g])          # G·d_g ≤ D
A_f⁰ = (1/G)·1_{G×G}
ΔA_f(C) = Up( SiLU( Down( C̄ ) ) ),   C̄ = mean_tokens(C)   # rank r, shared
A_f(C) = A_f⁰ + ΔA_f(C)                             # [B,G,G] or [G,G]
Z'   = einsum("bngd,bgh→bnhd", Z, A_f(C))          # propagation over G only
P_f  = Out_f( GroupOut( reshape(Z', [B,N,G·d_g]) ) )
```
No token-level `N×N` matrix; coupling lives only in the group dimension `G`.
无 token 级 N×N 矩阵；耦合只发生在群体维 G 上。

Optional selective gather: only indices `q` are updated (`Query/KV Gather`), rest get zero increment.
可选选择性 Gather：只更新索引 `q` 处，其余增量为零。

## 3. Cross-Domain Coupling | 跨域耦合

```
γ_s, γ_f = cap · sigmoid(log_γ_s/f)           # 0 < γ < cap (ACT cap=0.1; legacy 0.999)
g        = min(1, (step+1)/warmup_steps)        # ACT warmup factor
P̃_s = P_s ⊙ ( 1 + γ_s · g · tanh(Proj_{f→s}(P_f)) )
P̃_f = P_f ⊙ ( 1 + γ_f · g · tanh(Proj_{s→f}(P_s)) )
P_SXPL = P̃_s + P̃_f
```
Telemetry | 监控量：`ρ_s = RMS(P̃_s)/RMS(P_s)`, `ρ_f` — bounded to detect coupling blow-up.
用于检测耦合放大的有界监控量。

## 4. State Update | 状态更新

```
α      = softplus(log_α),  log_α(0) = -6  → α(0) ≈ 0.0025
Q'     = Q + α · LayerNorm(P_SXPL)           (LayerNorm without affine)
```

**Step-0 identity | Step-0 恒等**: `Out_s`, `Out_f` zero-initialized and `α(0)≈0` ⇒
`Q' ≈ Q`; the selftest asserts `max|Q'−Q| = 0` at init.
`Out_s`/`Out_f` 零初始化且 `α(0)≈0`，自测断言初始化时 `max|Q'−Q| = 0`。

## 5. Complexity | 复杂度

| Term | Cost | Note |
|---|---|---|
| Spatial Ripple | `O(B·D·F·H·W·k³·D)` depthwise | local, no global adjacency | 局部，无全局邻接 |
| Functional Ripple | `O(B·N·G·d_g·(D+G))` | group-level coupling, no N×N | 群体级耦合，无 N×N |
| Cross-Domain | `O(B·N·D)` | two same-dim projections | 两次同维投影 |
| State Update | `O(B·N·D)` | one LayerNorm | 一次 LayerNorm |

Propagation steps = 1; state order = 1; no global second-order velocity state.
传播步数=1；状态阶数=1；无全局二阶速度状态。
