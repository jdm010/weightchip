"""Chart and yield model from defects_results.json (written by defects.py).

Yield model (standard Poisson): a die of area A with random spot defects at density D0 is fully working
with probability exp(-D0 * A). If defects in the weight ROM (a fraction f of the die) do not need repair,
because the model absorbs them, only the rest of the die has to be perfect: exp(-D0 * A * (1 - f)).
"""

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "defects_results.json")))
meta, clean = R["meta"], R["clean"]
KINDS = [("code", "weight bits (any)", "#2b6cb0"), ("sign", "sign bits only", "#805ad5"),
         ("magnitude", "magnitude bits only", "#2f855a"), ("scale", "group-scale bits", "#dd6b20"), ("scale_guarded", "group-scale bits, with scale guard", "#f6ad55"),
         ("line", "line defects (1,024 weights)", "#c53030"), ("lane", "dead row lanes", "#718096")]


def series(kind):
    pts = []
    for k, runs in R.items():
        if k.startswith(kind + " "):
            p = float(k.split()[1])
            ppl = sum(r["ppl"] for r in runs) / len(runs)
            agree = sum(r["agree"] for r in runs) / len(runs)
            ok = sum(sum(a[1] for a in r["answers"]) for r in runs) / len(runs)
            changed = sum(r["changed"] for r in runs) / len(runs)
            worst = max(r["ppl"] for r in runs)
            pts.append((p, ppl, agree, ok, changed, worst))
    return sorted(pts)


def tolerated(kind, max_rise=0.03, min_agree=0.99):
    """Largest tested rate where every seed stays within max_rise of clean perplexity (the control, a change
    no defect could be that small, already moves it ~1%) and keeps min_agree of confident next tokens."""
    best = None
    for p, ppl, agree, ok, changed, worst in series(kind):
        if worst == worst and worst <= clean["ppl"] * (1 + max_rise) and agree >= min_agree:
            best = (p, changed)
        else:
            break
    return best


fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for kind, label, c in KINDS:
    s = series(kind)
    if not s:
        continue
    axes[0].plot([x[0] for x in s], [min(x[1] / clean["ppl"], 1e3) if x[1] == x[1] else 1e3 for x in s], "o-",
                 color=c, label=label, ms=4)
    axes[1].plot([x[0] for x in s], [x[2] * 100 for x in s], "o-", color=c, label=label, ms=4)
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].axhline(1.03, color="#999", ls="--", lw=1)
axes[0].text(1.2e-7, 1.06, "+3%", color="#777")
axes[0].set_ylabel("perplexity / defect-free (1000 = broken)")
axes[0].set_xlabel("defect rate (per bit; per line or per row for those two)")
axes[1].set_xscale("log")
axes[1].set_ylabel("% confident next tokens unchanged")
axes[1].set_xlabel("defect rate")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=4, loc="lower center")
for a in axes:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout(rect=(0, 0.12, 1, 1))
os.makedirs(os.path.join(HERE, "docs/figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "docs/figures/defects.svg"), facecolor="white")

print(f"clean perplexity {clean['ppl']:.3f} on {meta['tokens']} tokens; {meta['weight_bits']:,} weight bits, "
      f"{meta['scale_bits']:,} scale bits, {meta['rows']:,} rows\n")
print(f"control (one matrix x (1+1e-6)): ppl {R['control']['ppl']:.3f}, confident agree {R['control']['agree']:.4f}\n")
print("| Fault | Tolerated rate (<= +3% perplexity and >= 99% confident tokens, every seed) | Damaged weights / scales / rows at that rate |")
print("|---|---|---|")
for kind, label, _ in KINDS:
    t = tolerated(kind)
    print(f"| {label} | {t[0]:g} | {t[1]:,.0f} |" if t else f"| {label} | below lowest rate tested | - |")

print("\nPer-rate detail:")
for kind, label, _ in KINDS:
    for p, ppl, agree, ok, changed, worst in series(kind):
        print(f"  {label:30s} {p:8g}: changed {changed:>12,.0f}  ppl {ppl:9.3f} (worst {worst:9.3f})  "
              f"agree {agree:.3f}  answers {ok:.1f}/3")

print("\nYield (Poisson), D0 = defects per cm^2, f = share of die that is weight ROM:")
print("| Die | Area | D0 | Yield, every defect fatal | Yield, ROM defects absorbed (f=0.5) | (f=0.8) | Good dies per wafer, f=0.8 |")
print("|---|---|---|---|---|---|---|")
for name, A in [("Qwen3.5-0.8B (our ASAP7 estimate)", 1.9), ("Taalas HC1 size (Llama 3.1 8B)", 8.15)]:
    for D0 in (0.1, 0.2):
        y = math.exp(-D0 * A)
        y5, y8 = math.exp(-D0 * A * 0.5), math.exp(-D0 * A * 0.2)
        print(f"| {name} | {A} cm² | {D0} | {y:.0%} | {y5:.0%} | {y8:.0%} | {y8 / y:.2f}x |")
