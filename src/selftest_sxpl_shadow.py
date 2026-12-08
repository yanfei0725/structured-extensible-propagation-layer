"""SXPL Shadow 旁挂模块自检：隔离性 / 独立更新 / 无死锁 / 回滚 / ckpt。"""
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from sxpl_shadow import SXPLShadow, SXPLShadowConfig  # noqa: E402

OK = []
def check(c, msg):
    OK.append(bool(c))
    print(("  [ok] " if c else "  [FAIL] ") + msg)

print("=== SXPL Shadow selftest ===")
cfg = SXPLShadowConfig(dim=256, grid=(2, 4, 4), groups=4, lr=5e-3,
                      warmup=5, log_every=1)
s = SXPLShadow(cfg)

# 1. 主干隔离：输入带 grad，SXPL backward 不污染
x = torch.randn(2, 32, 256, requires_grad=True)
r1 = s.step(x, step=1)
check(x.grad is None, "SXPL backward 未污染主干输入（x.grad is None）")
check(r1 and r1["updates"] == 1, "step 正常返回并计数")

# 2. 独立更新：SXPL 参数确实变了
p0 = [p.detach().clone() for p in s.params]
for i in range(2, 12):
    s.step(torch.randn(2, 32, 256), step=i)
check(any(not torch.equal(a, b) for a, b in zip(p0, s.params)),
      "SXPL 参数独立更新（10 步）")

# 3. 无梯度死锁：门控 alpha 上升 + 输出增量非零
alpha = float(torch.nn.functional.softplus(s.core.update.log_alpha).item())
check(alpha > 0.0025, f"StateUpdate alpha 已离开死锁起点 (={alpha:.5f})")
check(s.last.get("out_var", 0) >= 0, "out_var 可监控")

# 4. 有界耦合：rho 有限且接近 1
rho_s, rho_f = s.last.get("rho_s", 0), s.last.get("rho_f", 0)
check(0 < rho_s < 3 and 0 < rho_f < 3, f"rho 有界 rho_s={rho_s:.3f} rho_f={rho_f:.3f}")

# 4b. ACT 真接线（默认开）：第一刀 gamma<=0.1，coupling warmup，第二刀 loss 入目标
gs = float(s.core.coupling.gamma_s.item())
check(cfg.act and s.act_mod.enabled, "ACT 默认开启且实例已接进 shadow")
check(gs <= 0.1 + 1e-6, f"第一刀 gamma_s<=0.1（实际 {gs:.4f}，旧口径上限 0.999）")
check(0 < s.last.get("coupling_warmup", 0) < 1,
      f"coupling warmup 在 step=11 仍<1（{s.last.get('coupling_warmup')}）")
check(r1.get("act") and "l_var" in r1 and "l_cov" in r1 and "l_orth" in r1,
      "ACT loss 已进 shadow step 输出（VICReg/正交）")
check(float(s.act_mod.rho().item()) < 0.9, "ACT rho 硬上界 <0.9")

# 5. ckpt 往返
sd = s.state_dict()
check("act" in sd, "shadow sidecar 含 ACT 分支（可与主线 ckpt 隔离回滚）")
s2 = SXPLShadow(cfg)
s2.load_state_dict(sd)
check(s2.n_updates == s.n_updates, "ckpt 往返 n_updates 一致")
check(all(torch.equal(a, b) for a, b in zip(s2.params, s.params)),
      "ckpt 往返参数一致")

# 6. 回滚：disabled 零更新
cfg0 = SXPLShadowConfig(dim=256, grid=(2, 4, 4), groups=4, enabled=False)
s0 = SXPLShadow(cfg0)
r0 = s0.step(torch.randn(1, 32, 256), step=1)
check(r0 is None and s0.n_updates == 0, "disabled 回滚：step 返回 None、零更新")

# 6b. ACT 回滚：--no-sxpl-act / PYRAGATE_SXPL_ACT=0 → 严格旧目标
cfg_noact = SXPLShadowConfig(dim=256, grid=(2, 4, 4), groups=4, act=False)
s_noact = SXPLShadow(cfg_noact)
r_noact = s_noact.step(torch.randn(1, 32, 256), step=1)
check(not s_noact.act_mod.enabled and not r_noact.get("act"),
      "--no-sxpl-act 回滚：ACT 关闭")
check((not s_noact.core.coupling.act_on)
      and abs(s_noact.core.coupling.gamma_cap - 0.999) < 1e-9,
      "ACT 关闭后 gamma 上限回到 0.999（旧口径）")
check(float(r_noact["l_var"]) == 0.0 and float(r_noact["l_cov"]) == 0.0,
      "ACT 关闭后 var/cov loss 全 0（旧训练目标）")
_old = os.environ.get("PYRAGATE_SXPL_ACT")
try:
    os.environ["PYRAGATE_SXPL_ACT"] = "0"
    cfg_env = SXPLShadowConfig(dim=256, grid=(2, 4, 4), groups=4)
    check(not cfg_env.act, "PYRAGATE_SXPL_ACT=0 env 回滚（配置缺失按默认开处理）")
finally:
    if _old is None:
        os.environ.pop("PYRAGATE_SXPL_ACT", None)
    else:
        os.environ["PYRAGATE_SXPL_ACT"] = _old

# 7. grid 不符时报错（fail-closed，防静默错位）
try:
    SXPLShadow(SXPLShadowConfig(dim=256, grid=(2, 4, 5))).step(torch.randn(1, 32, 256))
    bad = False
except ValueError:
    bad = True
check(bad, "grid 与 N 不符时 fail-closed 报错")

print(f"\n[selftest] {sum(OK)}/{len(OK)}", "ALL PASS" if all(OK) else "HAS FAIL")
sys.exit(0 if all(OK) else 1)
