#!/usr/bin/env python3
"""用 data/*.json 的真实数据生成 SVG 图表（无外部依赖）。"""
import json, os
from pathlib import Path
R = Path(__file__).resolve().parents[1]
D = R / "data"
A = R / "assets"
A.mkdir(exist_ok=True)
tr = json.loads((D / "training_series.json").read_text())
ev = json.loads((D / "eval_metrics.json").read_text())

IV = "#E8DFCA"; RED = "#B92727"; BLK = "#171717"; GRY = "#77766F"; BR = "#D3B45C"; PAP = "#F2EBDC"

def svg(w, h, title, sub):
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
         f'<rect width="{w}" height="{h}" fill="{IV}"/>',
         f'<text x="30" y="38" font-size="19" font-weight="700" fill="{BLK}">{title}</text>',
         f'<text x="30" y="58" font-size="12" fill="{RED}">{sub}</text>',
         f'<text x="{w-24}" y="38" font-size="10" text-anchor="end" fill="{GRY}">SXPL · real data · 2026-12-08</text>']
    return p

def axes(p, x0, y0, pw, ph, xmin, xmax, ymin, ymax, xlabel, ylabel):
    for i in range(6):
        y = y0 + ph * i / 5
        p.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#B9AF98" stroke-width="1" opacity="0.5"/>')
        val = ymax - (ymax-ymin)*i/5
        p.append(f'<text x="{x0-8}" y="{y+4:.1f}" font-size="10" text-anchor="end" fill="{GRY}">{val:.2f}</text>')
    p.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{BLK}" stroke-width="1.5"/>')
    p.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{BLK}" stroke-width="1.5"/>')
    p.append(f'<text x="{x0+pw/2}" y="{y0+ph+22}" font-size="11" text-anchor="middle" fill="{BLK}">{xlabel}</text>')
    p.append(f'<text x="14" y="{y0+ph/2}" font-size="11" fill="{BLK}" transform="rotate(-90 14 {y0+ph/2})" text-anchor="middle">{ylabel}</text>')
    return lambda x, y: (x0 + (x-xmin)/(xmax-xmin)*pw, y0 + ph - (y-ymin)/(ymax-ymin)*ph)

def series(p, pts, color, label, width=2.5):
    if not pts: return
    d = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i,(x,y) in enumerate(pts))
    p.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    for x,y in pts:
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}"/>')
    p.append(f'<text x="{pts[-1][0]+6:.1f}" y="{pts[-1][1]+4:.1f}" font-size="10" fill="{color}">{label}</text>')

def save(p, name):
    p.append('</svg>')
    (A/name).write_text("\n".join(p), encoding="utf-8")
    print("[chart]", name)

# 1) 训练 loss / gnorm
st = [s for s in tr["steps"] if s.get("step") and s.get("loss")]
xx = [int(s["step"]) for s in st]; lo = [float(s["loss"]) for s in st]; gn = [float(s["gnorm"]) for s in st]
p = svg(880, 420, "Training stability | 训练稳定性", "step 2570→2670, real log-derived values (11 sampled log lines)")
f = axes(p, 70, 80, 740, 280, min(xx), max(xx), 0, max(12,max(gn)), "step", "value")
series(p, [(f(x,l)[0], f(x,l)[1]) for x,l in zip(xx,lo)], RED, "loss")
series(p, [(f(x,g)[0], f(x,g)[1]) for x,g in zip(xx,gn)], BLK, "gnorm")
save(p, "chart_training_stability.svg")

# 2) Shadow rho / rank
sh = [s for s in tr["shadow"] if s.get("step") and s.get("rank")]
xs = [int(s["step"]) for s in sh]; rk = [int(s["rank"]) for s in sh]
rh = [float(s["rho"].split("/")[0]) if "/" in str(s["rho"]) else float(s["rho"]) for s in sh]
p = svg(880, 420, "SPL Shadow anti-collapse telemetry | 旁挂抗坍缩遥测", "effective rank and coupling rho, real values from [dpl-shadow] log lines")
f = axes(p, 70, 80, 740, 280, min(xs), max(xs), 0, max(1200,max(rk)), "step", "effective rank")
series(p, [(f(x,r)[0], f(x,r)[1]) for x,r in zip(xs,rk)], BR, "rank")
# rho 用右轴近似映射（0~1.2 -> 0~1200）
series(p, [(f(x,r*1000)[0], f(x,r*1000)[1]) for x,r in zip(xs,rh)], RED, "rho x1000")
save(p, "chart_shadow_telemetry.svg")

# 3) 四档评测 PSNR/SSIM 对比（2470 vs 2570）
bands = ["low","mid","high","pure_noise"]
def bavg(step, b, key):
    vals=[s[key] for s in ev["steps"][step]["bands"].get(b,[]) if s.get(key) is not None]
    return sum(vals)/len(vals) if vals else 0
p = svg(880, 440, "Four noise bands | 四档噪声评测对比", "step 2470 vs 2570, mean PSNR (raw weights, paired-source b2)")
f = axes(p, 70, 80, 740, 280, 0, 3, 0, 8, "band (0=low,1=mid,2=high,3=pure_noise)", "PSNR (dB)")
for step,col in (("2470",GRY),("2570",RED)):
    pts=[(f(i+0.85 if step=="2470" else i+1.15, bavg(step,b,"psnr"))[0], f(i+0.85 if step=="2470" else i+1.15, bavg(step,b,"psnr"))[1]) for i,b in enumerate(bands)]
    series(p, pts, col, f"step{step}")
save(p, "chart_eval_bands.svg")

# 4) 步速
p = svg(880, 360, "Step time | 训练步速（真实）", "first step 54.99s (cold compile), steady 10-16s/step")
ss = [float(s["spd_s"]) for s in st if s.get("spd_s")]
p.append(f'<rect x="70" y="90" width="740" height="230" fill="{PAP}" stroke="{BLK}" stroke-width="1.5"/>')
labels=[("first step", ss[0] if ss else 0), ("median", sorted(ss)[len(ss)//2] if ss else 0), ("steady min", min(ss) if ss else 0)]
for i,(lab,v) in enumerate(labels):
    y=130+i*70
    p.append(f'<text x="95" y="{y}" font-size="14" fill="{BLK}">{lab}</text>')
    p.append(f'<rect x="260" y="{y-16}" width="{min(520,v*12):.0f}" height="22" fill="{RED if i==2 else BR}"/>')
    p.append(f'<text x="{270+min(520,v*12):.0f}" y="{y}" font-size="13" font-weight="700" fill="{BLK}">{v:.2f}s</text>')
save(p, "chart_step_time.svg")

# 5) 模块数据流（架构补充图）
p = svg(920, 460, "SXPL dataflow | 双域传播数据流", "no global N×N adjacency; extensible propagation domains (X)")
boxes=[(60,180,150,80,"Input Q","[B,N,D] + grid"),(280,90,180,90,"Spatial Ripple","3×3×3 DWConv"),
       (280,290,180,90,"Functional Ripple","G groups, A_f(C)"),(540,180,190,100,"Cross-Domain","γ &lt; cap, warmup g"),
       (790,180,110,100,"State Update","Q'=Q+α·Norm")]
for x,y,w,h,t1,t2 in boxes:
    p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{PAP}" stroke="{BLK}" stroke-width="2"/>')
    p.append(f'<text x="{x+w/2}" y="{y+30}" font-size="13" font-weight="700" text-anchor="middle" fill="{BLK}">{t1}</text>')
    p.append(f'<text x="{x+w/2}" y="{y+52}" font-size="10.5" text-anchor="middle" fill="{RED}">{t2}</text>')
p.append(f'<path d="M210 220 C240 220 250 135 280 135 M210 235 C240 235 250 335 280 335 M460 135 C500 135 510 220 540 220 M460 335 C500 335 510 240 540 240 M730 230 C755 230 765 230 790 230" fill="none" stroke="{BLK}" stroke-width="2.4"/>')
p.append(f'<text x="60" y="420" font-size="11" fill="{GRY}">Extensible (X): additional propagation domains can be plugged in without changing the coupling contract.</text>')
save(p, "chart_dataflow.svg")
print("ALL CHARTS DONE")
