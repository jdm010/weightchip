"""Vector instruction set for the Weightchip sequencer, the per-token program, and a reference
executor built on golden.py's primitives.

Every instruction works on 4-D strided views of one fp32 scratch memory:
    element (i3, i2, i1, i0) of an operand lives at
    base + pos * pos_stride + i3*s3 + i2*s2 + i1*s1 + i0*s0
Loop counts may be "T" (= pos + 1, the current context length) for attention.

Ops
  ADD, SUB, MUL        dst = a op b                      (SUB = add(a, neg(b)), as golden)
  NEG, EXP, RSQRT, RECIP, SIGMOID, SILU, SOFTPLUS        dst = f(a)
  TSUM, MAX            dst[i3,i2,i1] = reduce over i0     (TSUM: golden.tree_sum)
  COPY                 dst = a
  MV  m                dst[0:out] = matrix m (src a[0:inp]), via the int8 quantiser
  EMBED                dst[0:1024] = dequantised head row of the input token
  HEAD                 dst = logits (matrix "head"), then argmax
  DELTA                fused DeltaNet state engine, 16 heads: a = q|k|v (3 x 2048), b = beta|decay
                       (2 x 16), c = state S (16 x 128 x 128, updated), dst = o (2048)
  ATTN                 attention engine, 8 query heads: a = q (8 x 256), b = K cache, c = V cache
                       (each [2][TMAX][256]), T = pos + 1, dst = out (8 x 256)
The executor must reproduce golden.Chip.step exactly; the Verilog sequencer must reproduce the
executor exactly.
"""

from dataclasses import dataclass, field

import numpy as np

import golden as g

F = np.float32
TMAX = 1024  # context length the chip is built for in this version


@dataclass
class Opnd:
    base: int
    s: tuple = (0, 0, 0, 1)  # strides for i3, i2, i1, i0
    pos: int = 0  # base += pos * this


@dataclass
class Ins:
    op: str
    dst: Opnd = None
    a: Opnd = None
    b: Opnd = None
    n: tuple = (1, 1, 1, 1)  # loop counts (i3, i2, i1, i0); may contain "T"
    m: str = None  # matrix name for MV
    note: str = ""
    c: Opnd = None  # fourth operand (DELTA, ATTN)


@dataclass
class Program:
    ins: list = field(default_factory=list)
    size: int = 0
    names: dict = field(default_factory=dict)
    consts: dict = field(default_factory=dict)  # address -> fp32 array preloaded

    def alloc(self, name, n, init=None):
        a = self.size
        self.names[name] = (a, n)
        self.size += n
        if init is not None:
            self.consts[a] = np.asarray(init, F).reshape(-1)
        return a

    def const(self, name, v):
        if name in self.names:
            return self.names[name][0]
        return self.alloc(name, np.size(v), v)

    def emit(self, *a, **k):
        self.ins.append(Ins(*a, **k))


def V(base, n=None):
    """Contiguous vector operand."""
    return Opnd(base)


def S(base):
    """Scalar broadcast operand."""
    return Opnd(base, (0, 0, 0, 0))


# ---------------------------------------------------------------- building the per-token program


def build(chip, fast=True):
    P = Program()
    P.fast = fast
    c = lambda name, v: P.const(name, v)  # noqa: E731
    x = P.alloc("x", 1024)
    h = P.alloc("h", 1024)
    t1 = P.alloc("t1", max(16 * 128 * 128, 8 * TMAX * 256))
    t2 = P.alloc("t2", 6144 * 4)
    sc = P.alloc("scalars", 64)

    def rmsnorm(dst, src, w1, rows, n):
        """golden.rmsnorm on `rows` vectors of length n at src (contiguous)."""
        inv_n, eps = c(f"1/{n}", F(1 / n)), c("eps", F(1e-6))
        P.emit("MUL", Opnd(t2), Opnd(src), Opnd(src), (1, 1, rows, n))
        P.emit("TSUM", Opnd(sc, (0, 0, 1, 0)), Opnd(t2, (0, 0, n, 1)), n=(1, 1, rows, n))
        P.emit("MUL", Opnd(sc), Opnd(sc), S(inv_n), (1, 1, 1, rows))
        P.emit("ADD", Opnd(sc), Opnd(sc), S(eps), (1, 1, 1, rows))
        P.emit("RSQRT", Opnd(sc), Opnd(sc), n=(1, 1, 1, rows))
        P.emit("MUL", Opnd(dst, (0, 0, n, 1)), Opnd(src, (0, 0, n, 1)), Opnd(sc, (0, 0, 1, 0)), (1, 1, rows, n))
        P.emit("MUL", Opnd(dst, (0, 0, n, 1)), Opnd(dst, (0, 0, n, 1)), Opnd(w1, (0, 0, 0, 1)), (1, 1, rows, n))

    P.emit("EMBED", Opnd(x))
    for i, L in enumerate(chip.L):
        pre = f"L{i}."
        rmsnorm(h, x, c(pre + "in_norm", L["in_norm"]), 1, 1024)
        if L["type"] == "linear_attention":
            mix = deltanet_prog(P, c, i, L, h, t1, t2, sc, pre)
        else:
            mix = attention_prog(P, c, i, L, h, t1, t2, sc, pre)
        P.emit("ADD", Opnd(x), Opnd(x), Opnd(mix), (1, 1, 1, 1024))
        rmsnorm(h, x, c(pre + "post_norm", L["post_norm"]), 1, 1024)
        gt = P.names.get("mlp_g", (None,))[0] or P.alloc("mlp_g", 3584)
        up = P.names.get("mlp_u", (None,))[0] or P.alloc("mlp_u", 3584)
        dn = P.names.get("mlp_d", (None,))[0] or P.alloc("mlp_d", 1024)
        P.emit("MV", Opnd(gt), Opnd(h), m=pre + "gate")
        P.emit("MV", Opnd(up), Opnd(h), m=pre + "up")
        P.emit("SILU", Opnd(gt), Opnd(gt), n=(1, 1, 1, 3584))
        P.emit("MUL", Opnd(gt), Opnd(gt), Opnd(up), (1, 1, 1, 3584))
        P.emit("MV", Opnd(dn), Opnd(gt), m=pre + "down")
        P.emit("ADD", Opnd(x), Opnd(x), Opnd(dn), (1, 1, 1, 1024))
    rmsnorm(h, x, c("final_norm", chip.final_norm), 1, 1024)
    P.alloc("logits", 248320)
    P.emit("HEAD", Opnd(P.names["logits"][0]), Opnd(h))
    return P


def deltanet_prog(P, c, i, L, h, t1, t2, sc, pre):
    qkv = P.names.get("dn_qkv", (None,))[0] or P.alloc("dn_qkv", 6144)
    z = P.names.get("dn_z", (None,))[0] or P.alloc("dn_z", 2048)
    ab = P.names.get("dn_ab", (None,))[0] or P.alloc("dn_ab", 32)
    o = P.names.get("dn_o", (None,))[0] or P.alloc("dn_o", 2048)
    out = P.names.get("dn_out", (None,))[0] or P.alloc("dn_out", 1024)
    win = P.alloc(pre + "conv_win", 6144 * 4)  # per channel: t-3, t-2, t-1, t (state lives here)
    Sst = P.alloc(pre + "S", 16 * 128 * 128)
    convw = c(pre + "conv", L["conv"])
    P.emit("MV", Opnd(qkv), Opnd(h), m=pre + "qkv")
    # conv window: slot 3 = this token; out = silu(tree_sum(win * w)); then shift left by one
    P.emit("COPY", Opnd(win + 3, (0, 0, 0, 4)), Opnd(qkv), n=(1, 1, 1, 6144))
    P.emit("MUL", Opnd(t2), Opnd(win), Opnd(convw), (1, 1, 1, 6144 * 4))
    P.emit("TSUM", Opnd(qkv, (0, 0, 1, 0)), Opnd(t2, (0, 0, 4, 1)), n=(1, 1, 6144, 4))
    P.emit("SILU", Opnd(qkv), Opnd(qkv), n=(1, 1, 1, 6144))
    for j in range(3):  # shift the window left one column at a time (column j+1 is read before it is overwritten)
        P.emit("COPY", Opnd(win + j, (0, 0, 0, 4)), Opnd(win + j + 1, (0, 0, 0, 4)), n=(1, 1, 1, 6144))
    q, k, v = qkv, qkv + 2048, qkv + 4096
    eps, isq = c("eps", F(1e-6)), c("1/sqrt128", F(1 / np.sqrt(128)))
    for vec in (q, k):  # l2norm per head
        P.emit("MUL", Opnd(t2), Opnd(vec), Opnd(vec), (1, 1, 1, 2048))
        P.emit("TSUM", Opnd(sc, (0, 0, 1, 0)), Opnd(t2, (0, 0, 128, 1)), n=(1, 1, 16, 128))
        P.emit("ADD", Opnd(sc), Opnd(sc), S(eps), (1, 1, 1, 16))
        P.emit("RSQRT", Opnd(sc), Opnd(sc), n=(1, 1, 1, 16))
        P.emit("MUL", Opnd(vec, (0, 0, 128, 1)), Opnd(vec, (0, 0, 128, 1)), Opnd(sc, (0, 0, 1, 0)), (1, 1, 16, 128))
    P.emit("MUL", Opnd(q), Opnd(q), S(isq), (1, 1, 1, 2048))
    P.emit("MV", Opnd(z), Opnd(h), m=pre + "z")
    beta, gg = ab, ab + 16
    P.emit("MV", Opnd(beta), Opnd(h), m=pre + "b")
    P.emit("SIGMOID", Opnd(beta), Opnd(beta), n=(1, 1, 1, 16))
    P.emit("MV", Opnd(gg), Opnd(h), m=pre + "a")
    P.emit("ADD", Opnd(gg), Opnd(gg), Opnd(c(pre + "dt_bias", L["dt_bias"])), (1, 1, 1, 16))
    P.emit("SOFTPLUS", Opnd(gg), Opnd(gg), n=(1, 1, 1, 16))
    P.emit("MUL", Opnd(gg), Opnd(c(pre + "negA", L["negA"])), Opnd(gg), (1, 1, 1, 16))
    P.emit("EXP", Opnd(gg), Opnd(gg), n=(1, 1, 1, 16))
    if P.fast:
        P.emit("DELTA", Opnd(o), Opnd(qkv), Opnd(ab), c=Opnd(Sst))
    else:
        # S *= exp(g) per head
        P.emit("MUL", Opnd(Sst, (0, 16384, 128, 1)), Opnd(Sst, (0, 16384, 128, 1)), Opnd(gg, (0, 1, 0, 0)), (1, 16, 128, 128))
        # kv[h, j] = sum_i S[h, i, j] k[h, i]   (product laid out (h, j, i) so i is innermost)
        P.emit("MUL", Opnd(t1, (0, 16384, 128, 1)), Opnd(Sst, (0, 16384, 1, 128)), Opnd(k, (0, 128, 0, 1)), (1, 16, 128, 128))
        kv = P.names.get("dn_kv", (None,))[0] or P.alloc("dn_kv", 2048)
        P.emit("TSUM", Opnd(kv, (0, 128, 1, 0)), Opnd(t1, (0, 16384, 128, 1)), n=(1, 16, 128, 128))
        P.emit("SUB", Opnd(kv), Opnd(v), Opnd(kv), (1, 1, 1, 2048))
        P.emit("MUL", Opnd(kv, (0, 0, 128, 1)), Opnd(kv, (0, 0, 128, 1)), Opnd(beta, (0, 0, 1, 0)), (1, 1, 16, 128))
        # S += k[:, :, None] * delta[:, None, :]
        P.emit("MUL", Opnd(t1, (0, 16384, 128, 1)), Opnd(k, (0, 128, 1, 0)), Opnd(kv, (0, 128, 0, 1)), (1, 16, 128, 128))
        P.emit("ADD", Opnd(Sst), Opnd(Sst), Opnd(t1), (1, 1, 1, 16 * 128 * 128))
        # o[h, j] = sum_i S[h, i, j] q[h, i]
        P.emit("MUL", Opnd(t1, (0, 16384, 128, 1)), Opnd(Sst, (0, 16384, 1, 128)), Opnd(q, (0, 128, 0, 1)), (1, 16, 128, 128))
        P.emit("TSUM", Opnd(o, (0, 128, 1, 0)), Opnd(t1, (0, 16384, 128, 1)), n=(1, 16, 128, 128))
    # gated RMSNorm per head: o * rsqrt(mean(o^2) + eps) * w * silu(z)
    P.emit("MUL", Opnd(t2), Opnd(o), Opnd(o), (1, 1, 1, 2048))
    P.emit("TSUM", Opnd(sc, (0, 0, 1, 0)), Opnd(t2, (0, 0, 128, 1)), n=(1, 1, 16, 128))
    P.emit("MUL", Opnd(sc), Opnd(sc), S(c("1/128", F(1 / 128))), (1, 1, 1, 16))
    P.emit("ADD", Opnd(sc), Opnd(sc), S(eps), (1, 1, 1, 16))
    P.emit("RSQRT", Opnd(sc), Opnd(sc), n=(1, 1, 1, 16))
    P.emit("MUL", Opnd(o, (0, 0, 128, 1)), Opnd(o, (0, 0, 128, 1)), Opnd(sc, (0, 0, 1, 0)), (1, 1, 16, 128))
    P.emit("MUL", Opnd(o, (0, 0, 128, 1)), Opnd(o, (0, 0, 128, 1)), Opnd(c(pre + "gnorm", L["norm"]), (0, 0, 0, 1)), (1, 1, 16, 128))
    P.emit("SILU", Opnd(z), Opnd(z), n=(1, 1, 1, 2048))
    P.emit("MUL", Opnd(o), Opnd(o), Opnd(z), (1, 1, 1, 2048))
    P.emit("MV", Opnd(out), Opnd(o), m=pre + "out")
    return out


def attention_prog(P, c, i, L, h, t1, t2, sc, pre):
    qg = P.names.get("at_qg", (None,))[0] or P.alloc("at_qg", 4096)
    kk = P.names.get("at_k", (None,))[0] or P.alloc("at_k", 512)
    vv = P.names.get("at_v", (None,))[0] or P.alloc("at_v", 512)
    qn = P.names.get("at_q", (None,))[0] or P.alloc("at_q", 2048)
    s_ = P.names.get("at_s", (None,))[0] or P.alloc("at_s", 8 * TMAX)
    ao = P.names.get("at_o", (None,))[0] or P.alloc("at_o", 2048)
    out = P.names.get("at_out", (None,))[0] or P.alloc("at_out", 1024)
    rot = P.names.get("at_rot", (None,))[0] or P.alloc("at_rot", 10 * 64)
    K = P.alloc(pre + "K", 2 * TMAX * 256)
    Vc = P.alloc(pre + "V", 2 * TMAX * 256)
    cos = c("rope_cos", chip_rope_table()[0])
    sin = c("rope_sin", chip_rope_table()[1])
    P.emit("MV", Opnd(qg), Opnd(h), m=pre + "q")
    P.emit("COPY", Opnd(qn, (0, 0, 256, 1)), Opnd(qg, (0, 0, 512, 1)), n=(1, 1, 8, 256))  # query halves
    P.emit("MV", Opnd(kk), Opnd(h), m=pre + "k")
    P.emit("MV", Opnd(vv), Opnd(h), m=pre + "v")
    rmsnorm_rows(P, c, qn, qn, c(pre + "q_norm", L["q_norm"]), 8, 256, t2, sc)
    rmsnorm_rows(P, c, kk, kk, c(pre + "k_norm", L["k_norm"]), 2, 256, t2, sc)
    for vec, rows in ((qn, 8), (kk, 2)):  # RoPE on dims 0..63 of each head
        x1, x2 = Opnd(vec, (0, 0, 256, 1)), Opnd(vec + 32, (0, 0, 256, 1))
        cs, sn = Opnd(cos, (0, 0, 0, 1), pos=32), Opnd(sin, (0, 0, 0, 1), pos=32)
        r1, r2, r3 = Opnd(rot, (0, 0, 32, 1)), Opnd(rot + 320, (0, 0, 32, 1)), Opnd(t2, (0, 0, 32, 1))
        n = (1, 1, rows, 32)
        P.emit("MUL", r1, x1, cs, n)              # x1 c
        P.emit("NEG", r3, x2, n=n)
        P.emit("MUL", r3, r3, sn, n)              # -x2 s
        P.emit("ADD", r1, r1, r3, n)              # o1
        P.emit("MUL", r2, x2, cs, n)              # x2 c
        P.emit("MUL", r3, x1, sn, n)              # x1 s
        P.emit("ADD", x2, r2, r3, n)              # o2 -> x2
        P.emit("COPY", x1, r1, n=n)               # o1 -> x1
    # append to the KV cache at this position
    P.emit("COPY", Opnd(K, (0, 0, TMAX * 256, 1), pos=256), Opnd(kk, (0, 0, 256, 1)), n=(1, 1, 2, 256))
    P.emit("COPY", Opnd(Vc, (0, 0, TMAX * 256, 1), pos=256), Opnd(vv, (0, 0, 256, 1)), n=(1, 1, 2, 256))
    if P.fast:
        P.emit("ATTN", Opnd(ao), Opnd(qn), Opnd(K), c=Opnd(Vc))
    else:
        # scores s[kh, rep, t] = sum_d K[kh, t, d] q[kh*4 + rep, d] / 16
        P.emit("MUL", Opnd(t1, (4 * TMAX * 256, TMAX * 256, 256, 1)), Opnd(K, (TMAX * 256, 0, 256, 1)),
               Opnd(qn, (1024, 256, 0, 1)), (2, 4, "T", 256))
        P.emit("TSUM", Opnd(s_, (4 * TMAX, TMAX, 1, 0)), Opnd(t1, (4 * TMAX * 256, TMAX * 256, 256, 1)), n=(2, 4, "T", 256))
        P.emit("MUL", Opnd(s_, (0, 0, TMAX, 1)), Opnd(s_, (0, 0, TMAX, 1)), S(c("1/16", F(1 / 16))), (1, 1, 8, "T"))
        P.emit("MAX", Opnd(sc, (0, 0, 1, 0)), Opnd(s_, (0, 0, TMAX, 1)), n=(1, 1, 8, "T"))
        P.emit("SUB", Opnd(s_, (0, 0, TMAX, 1)), Opnd(s_, (0, 0, TMAX, 1)), Opnd(sc, (0, 0, 1, 0)), (1, 1, 8, "T"))
        P.emit("EXP", Opnd(s_, (0, 0, TMAX, 1)), Opnd(s_, (0, 0, TMAX, 1)), n=(1, 1, 8, "T"))
        P.emit("TSUM", Opnd(sc, (0, 0, 1, 0)), Opnd(s_, (0, 0, TMAX, 1)), n=(1, 1, 8, "T"))
        P.emit("RECIP", Opnd(sc), Opnd(sc), n=(1, 1, 1, 8))
        P.emit("MUL", Opnd(s_, (0, 0, TMAX, 1)), Opnd(s_, (0, 0, TMAX, 1)), Opnd(sc, (0, 0, 1, 0)), (1, 1, 8, "T"))
        # out[kh*4+rep, d] = sum_t V[kh, t, d] p[kh*4+rep, t]   (product laid out (kh, rep, d, t))
        P.emit("MUL", Opnd(t1, (4 * 256 * TMAX, 256 * TMAX, TMAX, 1)), Opnd(Vc, (TMAX * 256, 0, 1, 256)),
               Opnd(s_, (4 * TMAX, TMAX, 0, 1)), (2, 4, 256, "T"))
        P.emit("TSUM", Opnd(ao, (1024, 256, 1, 0)), Opnd(t1, (4 * 256 * TMAX, 256 * TMAX, TMAX, 1)), n=(2, 4, 256, "T"))
    P.emit("COPY", Opnd(t2, (0, 0, 256, 1)), Opnd(qg + 256, (0, 0, 512, 1)), n=(1, 1, 8, 256))  # gate halves
    P.emit("SIGMOID", Opnd(t2), Opnd(t2), n=(1, 1, 1, 2048))
    P.emit("MUL", Opnd(ao), Opnd(ao), Opnd(t2), (1, 1, 1, 2048))
    P.emit("MV", Opnd(out), Opnd(ao), m=pre + "o")
    return out


def rmsnorm_rows(P, c, dst, src, w1, rows, n, t2, sc):
    inv_n, eps = c(f"1/{n}", F(1 / n)), c("eps", F(1e-6))
    P.emit("MUL", Opnd(t2), Opnd(src), Opnd(src), (1, 1, 1, rows * n))
    P.emit("TSUM", Opnd(sc, (0, 0, 1, 0)), Opnd(t2, (0, 0, n, 1)), n=(1, 1, rows, n))
    P.emit("MUL", Opnd(sc), Opnd(sc), S(inv_n), (1, 1, 1, rows))
    P.emit("ADD", Opnd(sc), Opnd(sc), S(eps), (1, 1, 1, rows))
    P.emit("RSQRT", Opnd(sc), Opnd(sc), n=(1, 1, 1, rows))
    P.emit("MUL", Opnd(dst, (0, 0, n, 1)), Opnd(src, (0, 0, n, 1)), Opnd(sc, (0, 0, 1, 0)), (1, 1, rows, n))
    P.emit("MUL", Opnd(dst, (0, 0, n, 1)), Opnd(dst, (0, 0, n, 1)), Opnd(w1, (0, 0, 0, 1)), (1, 1, rows, n))


_ROPE = None


def chip_rope_table():
    """cos/sin for positions 0..TMAX-1, 32 frequencies, built exactly as golden.Chip.rope does."""
    global _ROPE
    if _ROPE is None:
        import torch

        cfg_inv = (F(1) / (F(1e7) ** (np.arange(0, 64, 2, dtype=F) / F(64)))).astype(F)
        cs, sn = [], []
        for p in range(TMAX):
            fr = torch.tensor(np.float32(p)) * torch.from_numpy(cfg_inv)
            cs.append(fr.cos().numpy().astype(F))
            sn.append(fr.sin().numpy().astype(F))
        _ROPE = (np.stack(cs), np.stack(sn))
    return _ROPE


# ---------------------------------------------------------------- reference executor


UNARY = {"NEG": g.neg, "EXP": g.exp, "RSQRT": g.rsqrt, "RECIP": g.recip, "SIGMOID": g.sigmoid,
         "SILU": g.silu, "SOFTPLUS": g.softplus}


class Machine:
    def __init__(self, chip, prog):
        self.chip, self.P = chip, prog
        self.mats = {}
        for i, L in enumerate(chip.L):
            for k, v in L.items():
                if isinstance(v, g.Matrix):
                    self.mats[f"L{i}.{k}"] = v
        self.reset()

    def reset(self):
        self.mem = np.zeros(self.P.size, F)
        for a, v in self.P.consts.items():
            self.mem[a:a + len(v)] = v
        self.pos = 0

    def idx(self, o, n):
        n = [self.pos + 1 if d == "T" else d for d in n]
        base = o.base + self.pos * o.pos
        i3, i2, i1, i0 = np.ix_(*[np.arange(d) for d in n])
        return base + i3 * o.s[0] + i2 * o.s[1] + i1 * o.s[2] + i0 * o.s[3]

    def run(self, token):
        m = self.mem
        for I in self.P.ins:
            op = I.op
            if op in ("ADD", "SUB", "MUL"):
                a, b = m[self.idx(I.a, I.n)], m[self.idx(I.b, I.n)]
                r = g.add(a, b) if op == "ADD" else g.mul(a, b) if op == "MUL" else g.add(a, g.neg(b))
                m[self.idx(I.dst, I.n)] = r
            elif op in UNARY:
                m[self.idx(I.dst, I.n)] = UNARY[op](m[self.idx(I.a, I.n)])
            elif op == "COPY":
                m[self.idx(I.dst, I.n)] = m[self.idx(I.a, I.n)]
            elif op in ("TSUM", "MAX"):
                src = m[self.idx(I.a, I.n)]
                r = g.tree_sum(src) if op == "TSUM" else np.max(src, -1)
                n3 = I.n[:3] + (1,)
                m[self.idx(I.dst, n3)[..., 0]] = r
            elif op == "MV":
                M = self.mats[I.m]
                m[I.dst.base:I.dst.base + M.out] = M(m[I.a.base:I.a.base + M.inp])
            elif op == "DELTA":
                qkv = m[I.a.base:I.a.base + 6144]
                q, k, v = qkv[:2048].reshape(16, 128), qkv[2048:4096].reshape(16, 128), qkv[4096:].reshape(16, 128)
                beta, dec = m[I.b.base:I.b.base + 16], m[I.b.base + 16:I.b.base + 32]
                Sv = m[I.c.base:I.c.base + 16 * 128 * 128].reshape(16, 128, 128)
                Sv = g.mul(Sv, dec[:, None, None])
                kv = g.tree_sum(g.mul(Sv, k[:, :, None]), axis=1)
                delta = g.mul(g.add(v, g.neg(kv)), beta[:, None])
                Sv = g.add(Sv, g.mul(k[:, :, None], delta[:, None, :]))
                m[I.c.base:I.c.base + 16 * 128 * 128] = Sv.reshape(-1)
                m[I.dst.base:I.dst.base + 2048] = g.tree_sum(g.mul(Sv, q[:, :, None]), axis=1).reshape(-1)
            elif op == "ATTN":
                T = self.pos + 1
                q = m[I.a.base:I.a.base + 2048].reshape(8, 256)
                Kc = m[I.b.base:I.b.base + 2 * TMAX * 256].reshape(2, TMAX, 256)[:, :T]
                Vc = m[I.c.base:I.c.base + 2 * TMAX * 256].reshape(2, TMAX, 256)[:, :T]
                for hd in range(8):
                    kh = hd // 4
                    sc = g.mul(g.tree_sum(g.mul(Kc[kh], q[hd][None, :])), F(1 / 16))
                    e = g.exp(g.add(sc, g.neg(np.max(sc))))
                    p = g.mul(e, g.recip(g.tree_sum(e)))
                    m[I.dst.base + 256 * hd:I.dst.base + 256 * (hd + 1)] = g.tree_sum(g.mul(Vc[kh], p[:, None]), axis=0)
            elif op == "EMBED":
                m[I.dst.base:I.dst.base + 1024] = self.chip.head.row(token)
            elif op == "HEAD":
                m[I.dst.base:I.dst.base + 248320] = self.chip.head(m[I.a.base:I.a.base + 1024])
            else:
                raise ValueError(op)
        self.pos += 1
        lo = self.P.names["logits"][0]
        return m[lo:lo + 248320].copy()
