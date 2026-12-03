"""Speed model for the fast chip, computed from the real per-token instruction stream (isa.py).

Work per token is counted exactly from the program: weight MACs in matrix products, and fp32
element operations in everything else (split into DeltaNet state work, attention, and the rest).
Then cycles = MACs / matrix lanes + vector ops / vector width + per-instruction overhead
+ FPGA hand-offs, for a few hardware configurations.

Usage: perf.py
"""

import numpy as np

import golden as g
import isa

EXPENSIVE = {"EXP", "RSQRT", "RECIP", "SIGMOID", "SILU", "SOFTPLUS"}


def count(prog, T):
    macs = 0
    vec = {"deltanet_state": 0, "attention": 0, "other": 0}
    sfu = 0
    n_ins = 0
    for I in prog.ins:
        n_ins += 1
        if I.op in ("MV", "HEAD"):
            continue
        n = int(np.prod([T if d == "T" else d for d in I.n]))
        if "T" in I.n or I.op == "MAX":
            vec["attention"] += n
        elif n >= 16 * 128 * 128:
            vec["deltanet_state"] += n
        else:
            vec["other"] += n
        if I.op in EXPENSIVE:
            sfu += n
    return n_ins, vec, sfu


def main():
    chip = g.Chip("chip", layers=None)
    prog = isa.build(chip)
    mats = isa.Machine(chip, prog).mats
    macs = sum(M.out * M.inp for M in mats.values()) + chip.head.out * chip.head.inp
    print(f"per token: {len(prog.ins)} instructions, {macs / 1e6:.0f}M weight MACs "
          f"({chip.head.out * chip.head.inp / 1e6:.0f}M of them in the output head)")
    for T in (64, 1024):
        n_ins, vec, sfu = count(prog, T)
        tot = sum(vec.values())
        print(f"  context {T:5d}: {tot / 1e6:5.1f}M fp32 element ops "
              f"(DeltaNet state {vec['deltanet_state'] / 1e6:.1f}M, attention {vec['attention'] / 1e6:.1f}M, "
              f"other {vec['other'] / 1e6:.1f}M; special functions {sfu / 1e3:.0f}k)")
    print()
    configs = [
        # name, clock MHz, weight MACs per cycle, fp32 vector lanes, cycles overhead per instruction, hand-off us
        ("reference RTL (this sim)", 250, 64, 1, 4, 0),
        ("F2, 1 FPGA active at a time, DSP MACs, 256-wide vector", 250, 32768, 256, 16, 2.0),
        ("F2, same, 1024-wide vector", 250, 32768, 1024, 16, 2.0),
        ("ASIC 1 GHz, 32k MACs, 1024-wide vector", 1000, 32768, 1024, 8, 0),
        ("ASIC 1 GHz, 128k MACs, 4096-wide vector", 1000, 131072, 4096, 8, 0),
    ]
    for T in (64, 1024):
        n_ins, vec, sfu = count(prog, T)
        tot = sum(vec.values())
        print(f"context {T} tokens:")
        for name, mhz, lanes, width, ovh, hop in configs:
            cyc = macs / lanes + tot / width + n_ins * ovh
            t = cyc / (mhz * 1e6) + 8 * hop * 1e-6 * (hop > 0)
            mm = macs / lanes / cyc
            print(f"  {name:55s} {1 / t:9,.0f} tokens/s   (matrix share of time {mm:4.0%})")
        print()


if __name__ == "__main__":
    main()
