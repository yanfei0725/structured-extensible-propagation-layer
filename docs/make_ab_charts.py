#!/usr/bin/env python3
"""Generate A/B figures in the same Constructivist SVG style as make_charts.py.
Reads real measured values from data/nsp_hv_ab.json (no synthetic numbers).
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
D = R / "data"
A = R / "assets"
A.mkdir(exist_ok=True)
ab = json.loads((D / "nsp_hv_ab.json").read_text(encoding="utf-8"))

IV = "#E8DFCA"; RED = "#B92727"; BLK = "#171717"; GRY = "#77766F"; BR = "#D3B45C"; PAP = "#F2EBDC"
STAMP = "SXPL · real data · 2026-12-09"


def svg(w, h, title, sub):
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
         f'<rect width="{w}" height="{h}" fill="{IV}"/>',
         f'<text x="30" y="38" font-size="19" font-weight="700" fill="{BLK}">{title}</text>',
         f'<text x="30" y="58" font-size="12" fill="{RED}">{sub}</text>',
         f'<text x="{w-24}" y="38" font-size="10" text-anchor="end" fill="{GRY}">{STAMP}</text>']
    return p


def axes(p, x0, y0, pw, ph, xmin, xmax, ymin, ymax, xlabel, ylabel):
    for i in range(6):
        y = y0 + ph * i / 5
        p.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#B9AF98" stroke-width="1" opacity="0.5"/>')
        val = ymax - (ymax - ymin) * i / 5
        p.append(f'<text x="{x0-8}" y="{y+4:.1f}" font-size="10" text-anchor="end" fill="{GRY}">{val:.1f}</text>')
    p.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{BLK}" stroke-width="1.5"/>')
    p.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{BLK}" stroke-width="1.5"/>')
    p.append(f'<text x="{x0+pw/2}" y="{y0+ph+22}" font-size="11" text-anchor="middle" fill="{BLK}">{xlabel}</text>')
    p.append(f'<text x="14" y="{y0+ph/2}" font-size="11" fill="{BLK}" transform="rotate(-90 14 {y0+ph/2})" text-anchor="middle">{ylabel}</text>')
    return lambda x, y: (x0 + (x - xmin) / (xmax - xmin) * pw, y0 + ph - (y - ymin) / (ymax - ymin) * ph)


def series(p, pts, color, label, dash=False, width=2.5):
    if not pts:
        return
    d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    da = ' stroke-dasharray="7,4"' if dash else ""
    p.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da}/>')
    for x, y in pts:
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}"/>')
    p.append(f'<text x="{pts[-1][0]+6:.1f}" y="{pts[-1][1]+4:.1f}" font-size="10" fill="{color}">{label}</text>')


def save(p, name):
    p.append('</svg>')
    (A / name).write_text("\n".join(p), encoding="utf-8")
    print("[chart]", name)


# 1) gnorm A/B — red = new objective (matches house style accent), black = rollback
g = ab["per_step_gnorm"]
steps = g["step"]
p = svg(880, 420, "NSPH-V A/B: gradient norm | 梯度范数对照", "20-step single-variable A/B, identical sigma sequence, 11 logged points")
f = axes(p, 70, 80, 740, 280, min(steps), max(steps), 0, 18, "training step", "gnorm")
series(p, [(f(x, y)[0], f(x, y)[1]) for x, y in zip(steps, g["A_new"])], RED, "A: NSPH-V + f-loss")
series(p, [(f(x, y)[0], f(x, y)[1]) for x, y in zip(steps, g["B_rollback"])], BLK, "B: rollback", dash=True)
med = ab["results_steady_state_median"]
p.append(f'<text x="80" y="392" font-size="12" fill="{BLK}">Steady-state median (9 pts): A {med["gnorm"]["A_new"]:.3f} vs B {med["gnorm"]["B_rollback"]:.3f} = {med["gnorm"]["delta_pct"]:+.1f}% gnorm; cos {med["cos_prediction"]["A_new"]:.4f} vs {med["cos_prediction"]["B_rollback"]:.4f} (not degraded).</text>')
save(p, "chart_ab_gnorm.svg")

# 2) mechanism vs noise — scatter: w(t) red circles, Huber black squares
me = ab["mechanism_evidence"]
sig = g["sigma_mean"]
# reconstruct per-step w/huber is not in data; use the two documented endpoints + monotonic claim as bars
p = svg(880, 420, "Noise adaptation | 噪声自适应机制", "SNR weight w(t) and Pseudo-Huber value at high vs low noise (measured)")
p.append(f'<rect x="70" y="80" width="740" height="280" fill="{PAP}" stroke="{BLK}" stroke-width="1.5"/>')
rows = [
    ("high noise  sigma ~ 0.899", "w(t) = %.3f" % me["high_noise_sigma_0p899"]["w"], "Huber = %.3f" % me["high_noise_sigma_0p899"]["huber"]),
    ("low noise   sigma ~ 0.200", "w(t) = %.3f" % me["low_noise_sigma_0p200"]["w"], "Huber = %.3f" % me["low_noise_sigma_0p200"]["huber"]),
]
for i, (lab, wv, hv) in enumerate(rows):
    y = 140 + i * 110
    p.append(f'<text x="95" y="{y}" font-size="14" font-weight="700" fill="{BLK}">{lab}</text>')
    p.append(f'<rect x="360" y="{y-18}" width="{int(float(wv.split("=")[1])*420):.0f}" height="26" fill="{RED}"/>')
    p.append(f'<text x="{370+int(float(wv.split("=")[1])*420):.0f}" y="{y}" font-size="13" fill="{BLK}">{wv}</text>')
    p.append(f'<rect x="360" y="{y+14}" width="{int(float(hv.split("=")[1])*1200):.0f}" height="20" fill="{BR}"/>')
    p.append(f'<text x="{370+int(float(hv.split("=")[1])*1200):.0f}" y="{y+30}" font-size="12" fill="{BLK}">{hv}</text>')
p.append(f'<text x="95" y="350" font-size="12" fill="{GRY}">Red = SNR weight (higher at high sigma); gold = Pseudo-Huber value (lower at high sigma). Scale EMA {me["scale_EMA_nsS"]}.</text>')
save(p, "chart_noise_adaptation.svg")
print("AB CHARTS DONE")
