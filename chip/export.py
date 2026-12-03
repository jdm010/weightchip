"""Export the per-token program, constants and weights for the Verilog chip simulation.

Writes into OUTDIR:
  imem.hex     one 768-bit instruction per line (layout below; must match rtl/vpu.v)
  mem.hex      initial scratch memory (constants), with @address lines
  codes.hex    weight codes, 4*RB-bit words: [matrix][row block of RB][column], 4 bits per row
  scales.hex   bf16 scales, 1024-bit words: [matrix][row block][group]
  mtab.hex     per matrix: rows, cols, code base word, scale base word (32 bits each)
  params.vh    sizes
  expect.hex   golden logits' argmax per test token, and logits checksum file expect_logits.npy

Instruction word, 1024 bits (LSB first):
  [4:0] op, [8:5] T flags (n3..n0), [104:9] n3,n2,n1,n0 (24 bits each, n0 lowest),
  [120:105] matrix id, then dst, a, b, c operands, each 192 bits:
  base (32), pos multiplier (32), s0, s1, s2, s3 (32 each, signed)
"""

import os
import sys

import numpy as np

import golden as g
import isa

OPS = ["NOP", "ADD", "SUB", "MUL", "NEG", "EXP", "RSQRT", "RECIP", "SIGMOID", "SILU", "SOFTPLUS",
       "TSUM", "MAX", "COPY", "MV", "EMBED", "HEAD", "END", "DELTA", "ATTN"]


def opnd_bits(o):
    if o is None:
        return 0
    v = o.base & 0xFFFFFFFF
    v |= (o.pos & 0xFFFFFFFF) << 32
    for k, s in enumerate(reversed(o.s)):  # s0 first
        v |= (s & 0xFFFFFFFF) << (64 + 32 * k)
    return v


def ins_bits(I, mid):
    v = OPS.index(I.op)
    n = list(I.n)
    tflags = sum(1 << (3 - k) for k, d in enumerate(n) if d == "T")
    v |= tflags << 5
    for k, d in enumerate(reversed(n)):  # n0 first
        assert d == "T" or d < (1 << 24)
        v |= (0 if d == "T" else d) << (9 + 24 * k)
    v |= mid << 105
    v |= opnd_bits(I.dst) << 121
    v |= opnd_bits(I.a) << (121 + 192)
    v |= opnd_bits(I.b) << (121 + 384)
    v |= opnd_bits(I.c) << (121 + 576)
    return v


def main():
    out, layers, tokens = sys.argv[1], int(sys.argv[2]), [int(t) for t in sys.argv[3].split(",")]
    ngen = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # greedy tokens to generate after the prompt
    RB = int(sys.argv[5]) if len(sys.argv) > 5 else 64  # matrix rows per pass (lanes)
    K = int(sys.argv[6]) if len(sys.argv) > 6 else 1     # matrix columns per cycle
    VW = int(sys.argv[7]) if len(sys.argv) > 7 else 64   # vector lanes
    SW = int(sys.argv[8]) if len(sys.argv) > 8 else 8    # special-function lanes
    os.makedirs(out, exist_ok=True)
    chip = g.Chip("chip", layers=layers)
    prog = isa.build(chip)
    mach = isa.Machine(chip, prog)
    mats = dict(mach.mats)
    mats["head"] = chip.head
    names = list(mats)
    mid = {n: i for i, n in enumerate(names)}
    with open(f"{out}/imem.hex", "w") as f:
        for I in prog.ins + [isa.Ins("END")]:
            f.write("%0256x\n" % ins_bits(I, mid.get(I.m, mid["head"] if I.op in ("HEAD", "EMBED") else 0)))
    with open(f"{out}/mem.hex", "w") as f:
        for a, v in sorted(prog.consts.items()):
            f.write("@%x\n" % a)
            for w in v.view(np.uint32):
                f.write("%08x\n" % int(w))
    cbase = sbase = 0
    tab = []
    with open(f"{out}/codes.hex", "w") as fc, open(f"{out}/scales.hex", "w") as fs:
        for n in names:
            M = mats[n]
            rows, cols = M.out, M.inp
            q = M.codes.transpose(1, 0, 2).reshape(rows, cols).astype(np.int64)
            enc = np.abs(q) | ((q < 0).astype(np.int64) << 3)
            nb = (rows + RB - 1) // RB
            enc = np.vstack([enc, np.zeros((nb * RB - rows, cols), np.int64)])
            sc = M.scale.T.view(np.uint32) >> 16  # rows x groups, bf16 bits
            sc = np.vstack([sc, np.zeros((nb * RB - rows, cols // 32), np.uint32)])
            hexd = np.array(list("0123456789abcdef"))
            for b in range(nb):
                blk = enc[b * RB:(b + 1) * RB][::-1]  # last row first (MSB)
                lines = hexd[blk.T]  # cols x RB
                fc.write("\n".join("".join(r) for r in lines) + "\n")
                sblk = sc[b * RB:(b + 1) * RB][::-1].T  # groups x RB
                fs.write("\n".join("".join("%04x" % int(x) for x in r) for r in sblk) + "\n")
            tab.append((rows, cols, cbase, sbase))
            cbase += nb * cols
            sbase += nb * (cols // 32)
    with open(f"{out}/mtab.hex", "w") as f:
        for t in tab:
            f.write("".join("%08x" % x for x in reversed(t)) + "\n")
    # expected results from the reference executor (== golden, checked by check_isa.py)
    logits = []
    with open(f"{out}/tokens.hex", "w") as f:
        for t in tokens:
            f.write("%08x\n" % t)
            logits.append(mach.run(t))
    gen = []
    for _ in range(ngen):  # the chip feeds its own argmax back in
        gen.append(int(logits[-1].argmax()))
        logits.append(mach.run(gen[-1]))
    np.save(f"{out}/expect_gen.npy", np.array(gen))
    np.save(f"{out}/expect_logits.npy", np.stack(logits))
    lo = prog.names["logits"][0]
    with open(f"{out}/params.vh", "w") as f:
        f.write(f"localparam MEMW = {prog.size}, NINS = {len(prog.ins) + 1}, NMAT = {len(names)},\n"
                f"  RB = {RB}, K = {K}, VW = {VW}, SW = {SW}, TMAX = {isa.TMAX}, NCODE = {cbase}, NSCALE = {sbase}, NTOK = {len(tokens)}, NGEN = {ngen}, LOGITS = {lo}, HEADID = {mid['head']};\n")
    print(f"{len(prog.ins)} instructions, {len(names)} matrices, {cbase} code words, {sbase} scale words, "
          f"mem {prog.size} words; argmax {[int(l.argmax()) for l in logits]}")


if __name__ == "__main__":
    main()
