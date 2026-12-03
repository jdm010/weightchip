"""Golden model of the Weightchip v1 datapath for Qwen3.5-0.8B (see spec.md).

Every value the hardware produces is defined here exactly:
- matrix-vector products: int8 activations x 4-bit weight codes, exact integer group sums,
  then fp32 group-scale accumulation in group order;
- everything else: IEEE fp32 add/mul with round-to-nearest-even and subnormals flushed to zero,
  in the operation order written below; special functions use only fp32 add/mul and small tables.
The Verilog must reproduce these numbers bit for bit.

mode="float" keeps full-precision weights and float activations in the matrix products (to check
this implementation against transformers); mode="chip" is the hardware.
"""

import json
import math
import os
import struct

import numpy as np

F = np.float32
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "../models/qwen3.5-0.8b/model.safetensors")
CONFIG = os.path.join(HERE, "../models/qwen3.5-0.8b/config.json")
GROUP = 32
MIN_NORMAL = F(1.17549435e-38)

# ---------------------------------------------------------------- fp32 primitives (the FPU)


def ftz(x):
    x = np.asarray(x, dtype=F)
    return np.where(np.abs(x) < MIN_NORMAL, F(0), x).astype(F)


def add(a, b):
    return ftz(np.add(np.asarray(a, F), np.asarray(b, F), dtype=F))


def mul(a, b):
    return ftz(np.multiply(np.asarray(a, F), np.asarray(b, F), dtype=F))


def neg(a):
    return (-np.asarray(a, F)).astype(F)


def tree_sum(x, axis=-1):
    """Balanced binary tree of fp32 adds over `axis`, zero-padded to a power of two."""
    x = np.moveaxis(np.asarray(x, F), axis, -1)
    n = x.shape[-1]
    p = 1 << max(0, (n - 1).bit_length())
    if p != n:
        x = np.concatenate([x, np.zeros(x.shape[:-1] + (p - n,), F)], -1)
    while x.shape[-1] > 1:
        x = add(x[..., 0::2], x[..., 1::2])
    return x[..., 0]


def _parts(x):
    """x > 0 normal fp32 -> (mantissa in [1, 2) as fp32, unbiased exponent as int)."""
    b = np.asarray(x, F).view(np.uint32)
    e = ((b >> 23) & 0xFF).astype(np.int64) - 127
    m = ((b & 0x7FFFFF) | (127 << 23)).astype(np.uint32).view(F)
    return m, e


def _ldexp(x, e):
    return ftz(np.ldexp(np.asarray(x, F), np.asarray(e, np.int32)).astype(F))


# ---------------------------------------------------------------- special functions (the SFU)

LOG2E, LN2 = F(1.4426950408889634), F(0.6931471805599453)
LN2_HI, LN2_LO = F(0.693145751953125), F(1.428606765330187e-06)
EXP2_TABLE = np.array([2.0 ** (i / 64) for i in range(64)], F)
C1, C2, C3 = F(math.log(2)), F(math.log(2) ** 2 / 2), F(math.log(2) ** 3 / 6)
RSQRT_TABLE = np.array([1 / math.sqrt((1 + (i % 128 + 0.5) / 128) * (2 if i >= 128 else 1)) for i in range(256)], F)
RECIP_TABLE = np.array([1 / (1 + (i + 0.5) / 128) for i in range(128)], F)


def exp(x):
    x = np.clip(np.asarray(x, F), F(-87.0), F(88.0))
    n = np.floor(mul(x, LOG2E))
    # Cody-Waite: x - n*ln2 with ln2 split so n*LN2_HI is exact, then back to base 2.
    xr = add(add(x, neg(mul(n, LN2_HI))), neg(mul(n, LN2_LO)))
    f = mul(xr, LOG2E)  # ~[0, 1)
    i = np.clip(np.floor(f * F(64)), 0, 63).astype(np.int64)  # top 6 bits of the fraction
    r = add(f, neg(F(1 / 64) * i.astype(F)))  # ~[0, 1/64), exact
    p = add(F(1), mul(r, add(C1, mul(r, add(C2, mul(r, C3))))))
    return _ldexp(mul(EXP2_TABLE[i], p), n.astype(np.int64))


def rsqrt(x):
    """x > 0. Table on (exponent parity, 7 mantissa bits), then two Newton steps."""
    m, e = _parts(x)
    odd = (e & 1).astype(np.int64)
    m = np.where(odd == 1, mul(m, F(2)), m)  # m in [1, 4)
    e = e - odd
    idx = ((np.asarray(x, F).view(np.uint32) >> 16) & 0x7F).astype(np.int64) + 128 * odd
    y = RSQRT_TABLE[idx]
    for _ in range(2):
        t = mul(mul(mul(m, y), y), F(0.5))
        y = mul(y, add(F(1.5), neg(t)))
    return _ldexp(y, -(e // 2))


def recip(x):
    x = np.asarray(x, F)
    s = np.sign(x).astype(F)
    m, e = _parts(np.abs(x))
    idx = ((np.abs(x).view(np.uint32) >> 16) & 0x7F).astype(np.int64)
    y = RECIP_TABLE[idx]
    for _ in range(2):
        y = mul(y, add(F(2), neg(mul(m, y))))
    return mul(_ldexp(y, -e), s)


def log(x):
    """x > 0. log(m) by the atanh series on m in [0.707, 1.414)."""
    m, e = _parts(x)
    big = m > F(1.4142135)
    m = np.where(big, mul(m, F(0.5)), m)
    e = e + big
    s = mul(add(m, F(-1)), recip(add(m, F(1))))
    s2 = mul(s, s)
    p = F(1 / 9)
    for c in (F(1 / 7), F(1 / 5), F(1 / 3), F(1)):
        p = add(c, mul(s2, p))
    return add(mul(e.astype(F), LN2), mul(F(2), mul(s, p)))


def sigmoid(x):
    return recip(add(F(1), exp(neg(x))))


def silu(x):
    return mul(x, sigmoid(x))


def softplus(x):
    x = np.asarray(x, F)
    return np.where(x > F(20), x, log(add(F(1), exp(np.minimum(x, F(20)))))).astype(F)


# ---------------------------------------------------------------- weights


def _header():
    with open(MODEL, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


HEADER, BASE = _header()


def tensor(name):
    meta = HEADER["model.language_model." + name]
    s, e = meta["data_offsets"]
    with open(MODEL, "rb") as f:
        f.seek(BASE + s)
        raw = f.read(e - s)
    if meta["dtype"] == "BF16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(F).reshape(meta["shape"])
    return np.frombuffer(raw, "<f4").reshape(meta["shape"]).astype(F)


def bf16(x):
    """Round fp32 to bfloat16 (nearest even), returned as fp32."""
    b = np.asarray(x, F).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(F)


class Matrix:
    """One weight matrix as stored on the chip: 4-bit codes + bf16 group scales (or float, for checks)."""

    def __init__(self, w, mode):
        self.out, self.inp = w.shape
        self.mode = mode
        if mode == "float":
            self.w = w
            return
        g = self.inp // GROUP
        wg = w.reshape(self.out, g, GROUP)
        scale = bf16(np.abs(wg).max(-1) / F(7))
        safe = np.where(scale == 0, F(1), scale)
        codes = np.clip(np.rint(wg / safe[..., None]), -7, 7)
        self.codes = np.ascontiguousarray(codes.transpose(1, 0, 2)).astype(F)  # (groups, out, 32) for BLAS
        self.scale = np.ascontiguousarray(scale.T)  # (groups, out)

    def __call__(self, x):
        if self.mode == "float":
            return (self.w @ x).astype(F)
        mx = np.max(np.abs(x))
        if mx == 0:
            return np.zeros(self.out, F)
        xq = np.clip(np.rint(mul(x, mul(F(127), recip(mx)))), -127, 127).astype(F)
        part = np.matmul(self.codes, xq.reshape(-1, GROUP, 1))[..., 0]  # exact integer group sums
        acc = np.zeros(self.out, F)
        for g in range(part.shape[0]):
            acc = add(acc, mul(part[g], self.scale[g]))
        return mul(acc, mul(mx, F(1 / 127)))

    def row(self, i):
        """Dequantised row (embedding lookup from the tied head)."""
        if self.mode == "float":
            return self.w[i]
        return mul(self.codes[:, i, :], self.scale[:, i, None]).reshape(-1)


# ---------------------------------------------------------------- model


def rmsnorm(x, w1):
    """Zero-centred RMSNorm over the last axis; w1 = 1 + weight (precomputed fp32)."""
    n = x.shape[-1]
    r = rsqrt(add(mul(tree_sum(mul(x, x)), F(1 / n)), F(1e-6)))
    return mul(mul(x, r[..., None]), w1)


def l2norm(x):
    return mul(x, rsqrt(add(tree_sum(mul(x, x)), F(1e-6)))[..., None])


class Chip:
    def __init__(self, mode="chip", layers=None):
        cfg = json.load(open(CONFIG))["text_config"]
        self.cfg, self.mode = cfg, mode
        self.types = cfg["layer_types"][: layers or cfg["num_hidden_layers"]]
        M = lambda n: Matrix(tensor(n), mode)  # noqa: E731
        one = lambda n: add(F(1), tensor(n))  # noqa: E731
        self.head = M("embed_tokens.weight")
        self.final_norm = one("norm.weight")
        self.L = []
        for i, t in enumerate(self.types):
            p = f"layers.{i}."
            L = dict(type=t, in_norm=one(p + "input_layernorm.weight"), post_norm=one(p + "post_attention_layernorm.weight"),
                     gate=M(p + "mlp.gate_proj.weight"), up=M(p + "mlp.up_proj.weight"), down=M(p + "mlp.down_proj.weight"))
            if t == "linear_attention":
                a = p + "linear_attn."
                L.update(qkv=M(a + "in_proj_qkv.weight"), z=M(a + "in_proj_z.weight"), b=M(a + "in_proj_b.weight"),
                         a=M(a + "in_proj_a.weight"), out=M(a + "out_proj.weight"),
                         conv=tensor(a + "conv1d.weight")[:, 0, :], dt_bias=tensor(a + "dt_bias"),
                         negA=neg(exp(tensor(a + "A_log"))), norm=tensor(a + "norm.weight"))
            else:
                a = p + "self_attn."
                L.update(q=M(a + "q_proj.weight"), k=M(a + "k_proj.weight"), v=M(a + "v_proj.weight"),
                         o=M(a + "o_proj.weight"), q_norm=one(a + "q_norm.weight"), k_norm=one(a + "k_norm.weight"))
            self.L.append(L)
        # RoPE table exactly as transformers builds it (fp32): theta 1e7, first 64 dims of each head.
        dim = 64
        self.inv_freq = (F(1) / (F(cfg["rope_parameters"]["rope_theta"]) ** (np.arange(0, dim, 2, dtype=F) / F(dim)))).astype(F)
        self.reset()

    def reset(self):
        self.pos = 0
        self.conv_state = [np.zeros((6144, 3), F) for _ in self.L]
        self.S = [np.zeros((16, 128, 128), F) for _ in self.L]
        self.kv = [([], []) for _ in self.L]

    def rope(self, x):
        """x: (heads, 256); rotate-half on dims 0..63 with this position's fp32 cos/sin."""
        import torch  # the table is built with torch's fp32 cos/sin, as transformers does

        fr = torch.tensor(np.float32(self.pos)) * torch.from_numpy(self.inv_freq)
        c, s = fr.cos().numpy().astype(F), fr.sin().numpy().astype(F)
        x1, x2, rest = x[:, :32], x[:, 32:64], x[:, 64:]
        o1 = add(mul(x1, c), mul(neg(x2), s))
        o2 = add(mul(x2, c), mul(x1, s))
        return np.concatenate([o1, o2, rest], -1)

    def deltanet(self, i, L, h):
        qkv = L["qkv"](h)
        win = np.concatenate([self.conv_state[i], qkv[:, None]], 1)  # (6144, 4): t-3 .. t
        self.conv_state[i] = win[:, 1:]
        qkv = silu(tree_sum(mul(win, L["conv"])))
        q, k, v = qkv[:2048].reshape(16, 128), qkv[2048:4096].reshape(16, 128), qkv[4096:].reshape(16, 128)
        q = mul(l2norm(q), F(1 / math.sqrt(128)))
        k = l2norm(k)
        z = L["z"](h).reshape(16, 128)
        beta = sigmoid(L["b"](h))
        g = mul(L["negA"], softplus(add(L["a"](h), L["dt_bias"])))
        S = mul(self.S[i], exp(g)[:, None, None])
        kv = tree_sum(mul(S, k[:, :, None]), axis=1)
        delta = mul(add(v, neg(kv)), beta[:, None])
        S = add(S, mul(k[:, :, None], delta[:, None, :]))
        self.S[i] = S
        o = tree_sum(mul(S, q[:, :, None]), axis=1)  # (16, 128)
        r = rsqrt(add(mul(tree_sum(mul(o, o)), F(1 / 128)), F(1e-6)))
        o = mul(mul(mul(o, r[:, None]), L["norm"]), silu(z))
        return L["out"](o.reshape(-1))

    def attention(self, i, L, h):
        qg = L["q"](h).reshape(8, 512)
        q, gate = qg[:, :256], qg[:, 256:].reshape(-1)
        q = self.rope(rmsnorm(q, L["q_norm"]))
        k = self.rope(rmsnorm(L["k"](h).reshape(2, 256), L["k_norm"]))
        v = L["v"](h).reshape(2, 256)
        K, V = self.kv[i]
        K.append(k)
        V.append(v)
        Ks, Vs = np.stack(K, 1), np.stack(V, 1)  # (2, T, 256)
        out = np.zeros((8, 256), F)
        for hd in range(8):
            kh = hd // 4
            s = mul(tree_sum(mul(Ks[kh], q[hd][None, :])), F(1 / 16))  # (T,)
            e = exp(add(s, neg(np.max(s))))
            p = mul(e, recip(tree_sum(e)))
            out[hd] = tree_sum(mul(Vs[kh], p[:, None]), axis=0)
        o = mul(out.reshape(-1), sigmoid(gate))
        return L["o"](o)

    def step(self, token):
        """One token in, logits out (the chip itself outputs argmax(logits))."""
        x = self.head.row(token)
        for i, L in enumerate(self.L):
            h = rmsnorm(x, L["in_norm"])
            mix = self.deltanet(i, L, h) if L["type"] == "linear_attention" else self.attention(i, L, h)
            x = add(x, mix)
            h = rmsnorm(x, L["post_norm"])
            x = add(x, L["down"](mul(silu(L["gate"](h)), L["up"](h))))
        self.pos += 1
        return self.head(rmsnorm(x, self.final_norm))
