#!/usr/bin/env python3
"""从父项目真实日志/评测抽取数据 -> data/*.json（一次性，不上传脚本输出以外内容）。
真实数据：不编造。父项目路径通过 argv[1] 传入。
"""
import json, re, sys, os
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = ROOT.parent / "sxpl_repo" / "data"   # 由调用方覆盖更稳
OUT = Path(os.environ.get("SXPL_DATA_OUT", str(OUT)))
OUT.mkdir(parents=True, exist_ok=True)

# ---------- 训练时序 ----------
log = ROOT / "outputs/smoke_fresh_20261206_r4/logs/chain_to2670.log"
steps = []
if log.exists():
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("[step"):
            d = {}
            m = re.search(r"\bstep\s+(\d+)", line);  d["step"] = int(m.group(1)) if m else None
            for key, pat in (("loss", r"loss=([\d.]+)"), ("gnorm", r"gnorm=([\d.]+)"),
                             ("peak_gb", r"peak=([\d.]+)GB"), ("spd_s", r"spd=([\d.]+)s"),
                             ("lr", r"lr=([\d.eE-]+)"), ("rho", r"\brho=([\d./]+)")):
                mm = re.search(pat, line);  d[key] = mm.group(1) if mm else None
            steps.append(d)
# shadow 遥测
shadow = []
if log.exists():
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("[dpl-shadow] step="):
            d = {}
            m = re.search(r"step=(\d+)", line); d["step"] = int(m.group(1)) if m else None
            for key, pat in (("loss", r"loss=([\d.]+)"), ("rho", r"rho=([\d./]+)"),
                             ("rank", r"rank=(\d+)"), ("updates", r"upd=(\d+)")):
                mm = re.search(pat, line); d[key] = mm.group(1) if mm else None
            shadow.append(d)

train = {"source": "parent HELIOS-X / SDS run, step 2570->2670 (log-derived, not synthetic)",
         "config": {"micro_batch": 2, "accum": 2, "mem_frac": 0.96,
                    "attn": "full + Triton FA2", "allocator": "native (expandable_segments off)",
                    "warmup": "LR_RESUME_WARMUP=100, counter=n_applied"},
         "steps": steps, "shadow": shadow}
(OUT / "training_series.json").write_text(json.dumps(train, indent=2, ensure_ascii=False))

# ---------- 评测 ----------
evals = {}
for step, tag in ((2570, "step2570"), (2470, "step2470_fixed")):
    p = ROOT / f"outputs/sds_acceptance/{tag}/metrics.json"
    if p.exists():
        m = json.loads(p.read_text())
        agg = m.get("aggregate", {})
        bands = {}
        for s in m.get("per_sample", []):
            b = s.get("band", "?")
            sm = s.get("metrics", {})
            sp = sm.get("ssim_psnr") or {}
            bands.setdefault(b, []).append({
                "psnr": sp.get("psnr"),
                "ssim": sp.get("ssim"),
                "fid": (sm.get("fid") or {}).get("fid"),
                "fvd": (sm.get("fvd") or {}).get("fvd"),
                "lpips": (sm.get("lpips") or {}).get("value"),
            })
        evals[str(step)] = {"aggregate": {k: agg.get(k) for k in ("psnr","ssim","fid","fvd","flow","vmaf")},
                            "bands": bands}
evdata = {"source": "sds_eval_acceptance.py, four noise bands (low 0.15 / mid 0.50 / high 0.85 / pure_noise 1.00), raw weights, paired-source b2",
          "steps": evals}
(OUT / "eval_metrics.json").write_text(json.dumps(evdata, indent=2, ensure_ascii=False))

print("wrote", OUT / "training_series.json", len(steps), "steps,", len(shadow), "shadow")
print("wrote", OUT / "eval_metrics.json", list(evals))
