"""Draw the README figures from measured results (numbers copied from the files named below)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "figures")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "font.family": "sans-serif", "savefig.facecolor": "white"})
BLUE, GREY, ORANGE, GREEN, PURPLE = "#2b6cb0", "#a0aec0", "#dd6b20", "#2f855a", "#805ad5"

# 1. FPGA logic per weight (ECP5, Yosys): blocks/*/stat.txt and rom/*/stat_*.txt
fig, ax = plt.subplots(figsize=(6.4, 2.8))
rows = [("Adder tree per weight (CSD),\n128x128 block", 489877 / 16384, GREY),
        ("ROM as logic + shared products,\n128x1024 block", 65307 / 131072, BLUE),
        ("ROM in block RAM + shared products,\n128x1024 block", 15595 / 131072, BLUE),
        ("ROM in block RAM + shared products,\n768x1024 block", 93621 / 786432, BLUE)]
y = range(len(rows))[::-1]
ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows])
ax.set_xscale("log")
ax.set_yticks(list(y), [r[0] for r in rows])
for yi, r in zip(y, rows):
    ax.text(r[1] * 1.08, yi, f"{r[1]:.2g}", va="center")
ax.set_xlabel("FPGA LUT4 per 4-bit weight (log scale)")
ax.set_xlim(0.08, 100)
fig.tight_layout()
fig.savefig(f"{OUT}/fpga_area.svg")

# 2. 4-bit quality, chip arithmetic vs software 4-bit: sim_results*.json (8,176 WikiText tokens, 128-token windows)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
labels = ["per row", "groups of 128", "groups of 32"]
sw = [62.02, 37.81, 33.97]
chip = [63.82, 38.40, 34.67]
x = range(3)
ax.bar([i - 0.2 for i in x], sw, 0.4, label="software 4-bit (16-bit activations)", color=GREY)
ax.bar([i + 0.2 for i in x], chip, 0.4, label="chip arithmetic (4-bit weights, int8 activations)", color=BLUE)
ax.axhline(27.32, color=ORANGE, lw=1, ls="--")
ax.text(-0.45, 28.5, "full precision 27.3", color=ORANGE, ha="left", va="bottom")
ax.set_xticks(list(x), labels)
ax.set_xlabel("4-bit weights, one scale per ...")
ax.set_ylabel("perplexity (lower is better)")
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/quality.svg")

# 3. Where the cycles go per token, full model: chip/cycles.py (validated within 0.6% of simulation)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
cfgs = [("Config A\ncontext 16", 272, dict(matrix=.43, deltanet=.28, vector=.27, attention=.01, other=.01)),
        ("Config A\ncontext 1024", 417, dict(matrix=.28, deltanet=.18, vector=.18, attention=.36, other=0)),
        ("Config C\ncontext 16", 41, dict(matrix=.36, deltanet=.12, vector=.45, attention=.01, other=.06)),
        ("Config C\ncontext 1024", 59, dict(matrix=.25, deltanet=.08, vector=.31, attention=.32, other=.04))]
colors = dict(matrix=BLUE, vector=GREEN, deltanet=PURPLE, attention=ORANGE, other=GREY)
for i, (name, k, parts) in enumerate(cfgs[::-1]):
    left = 0
    for p, c in colors.items():
        ax.barh(i, k * parts[p], left=left, color=c, label=p if i == 0 else None)
        left += k * parts[p]
    ax.text(left + 4, i, f"{k}k", va="center")
ax.set_yticks(range(4), [c[0] for c in cfgs[::-1]])
ax.set_xlabel("thousand cycles per token (whole model)")
ax.legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(-0.05, 1.0), fontsize=9, handlelength=1, columnspacing=1)
fig.tight_layout()
fig.savefig(f"{OUT}/cycles.svg")
print("ok")
