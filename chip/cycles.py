"""Cycle count per token of rtl/vpu.v (wide version), from its state machine.

Usage: cycles.py LAYERS RB K VW SW T    -> prints cycles for one token at context length T
       cycles.py                        -> table of configurations for the full model
Checked against the cycle counts the Verilator simulation reports.
"""
import sys

import numpy as np

import golden as g
import isa


def cdiv(a, b):
    return -(-a // b)


def cycles(prog, mats, RB, K, VW, SW, T, DE=1, AE=1):
    total, parts = 0, {}

    def add(k, c):
        nonlocal total
        total += c
        parts[k] = parts.get(k, 0) + c

    sfu = {"EXP", "RSQRT", "RECIP", "SIGMOID", "SILU", "SOFTPLUS"}
    for I in prog.ins:
        add("fetch", 1)
        n3, n2, n1, n0 = [T if d == "T" else d for d in I.n]
        if I.op in ("MV", "HEAD"):
            M = mats[I.m] if I.op == "MV" else mats["head"]
            C, R = M.inp, M.out
            rpu = 32 // K
            add("matrix", 2 * cdiv(C, VW) + cdiv(R, RB) * (C // K + 2 * rpu + 3))
        elif I.op == "DELTA":
            add("deltanet", cdiv(16, DE) * 260)
        elif I.op == "ATTN":
            add("attention", cdiv(8, AE) * (3 * T + 36))
        elif I.op == "EMBED":
            add("other", 1024)
        elif I.op == "TSUM":
            packable = n0 > 1 and (n0 & (n0 - 1)) == 0 and n0 <= VW and I.a.s[3] == 1 and I.a.s[2] == n0
            if packable:
                add("vector", n3 * n2 * cdiv(n1, VW // n0))
            else:
                b = cdiv(n0, VW)
                per_row = 2 * b + (b - bin(b).count("1")) + (b.bit_length() + 1)
                add("vector", n3 * n2 * n1 * per_row)
        elif I.op == "MAX":
            add("vector", n3 * n2 * n1 * cdiv(n0, VW))
        else:
            L = SW if I.op in sfu else VW
            add("vector", n3 * n2 * n1 * cdiv(n0, L))
    return total, parts


def model(layers=None):
    chip = g.Chip("chip", layers=layers)
    prog = isa.build(chip)
    mats = dict(isa.Machine(chip, prog).mats)
    mats["head"] = chip.head
    return prog, mats


if __name__ == "__main__":
    if len(sys.argv) > 2:
        L, RB, K, VW, SW, T = map(int, sys.argv[1:7])
        prog, mats = model(L)
        tot, p = cycles(prog, mats, RB, K, VW, SW, T)
        print(tot, p)
    else:
        prog, mats = model()
        for RB, K, VW, SW, DE, AE in [(1024, 8, 64, 8, 1, 1), (1024, 8, 64, 8, 16, 8), (2048, 16, 128, 16, 16, 8),
                                      (4096, 32, 256, 32, 16, 8)]:
            for T in (16, 1024):
                tot, p = cycles(prog, mats, RB, K, VW, SW, T, DE, AE)
                print(f"RB={RB:5d} K={K:2d} VW={VW:3d} SW={SW:2d} engines {DE:2d}/{AE} ctx={T:5d}: {tot / 1e3:8.0f}k cycles/token -> "
                      f"{250e6 / tot:7,.0f} tok/s @250MHz, {1e9 / tot:7,.0f} @1GHz   "
                      + "  ".join(f"{k} {v / tot:.0%}" for k, v in sorted(p.items(), key=lambda kv: -kv[1])))
