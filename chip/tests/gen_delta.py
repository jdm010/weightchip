"""Vectors for delta_engine: real layer-0 DeltaNet state and inputs after a few tokens, all 16 heads."""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import golden as g
F = np.float32
chip = g.Chip("chip", layers=1)
for t in [785, 6722, 315, 9625]:
    chip.step(t)
L, i = chip.L[0], 0
# replay the start of golden deltanet for one more token, capturing the state engine's inputs
h = g.rmsnorm(chip.head.row(374), L["in_norm"])
qkv = L["qkv"](h)
win = np.concatenate([chip.conv_state[i], qkv[:, None]], 1)
qkv = g.silu(g.tree_sum(g.mul(win, L["conv"])))
q, k, v = qkv[:2048].reshape(16, 128), qkv[2048:4096].reshape(16, 128), qkv[4096:].reshape(16, 128)
q = g.mul(g.l2norm(q), F(1 / math.sqrt(128)))
k = g.l2norm(k)
beta = g.sigmoid(L["b"](h))
gg = g.mul(L["negA"], g.softplus(g.add(L["a"](h), L["dt_bias"])))
dec = g.exp(gg)
S0 = chip.S[i]
S = g.mul(S0, dec[:, None, None])
kv = g.tree_sum(g.mul(S, k[:, :, None]), axis=1)
delta = g.mul(g.add(v, g.neg(kv)), beta[:, None])
S = g.add(S, g.mul(k[:, :, None], delta[:, None, :]))
o = g.tree_sum(g.mul(S, q[:, :, None]), axis=1)
u = lambda a: a.astype(F).view(np.uint32)
def row(a):  # 128 fp32, element 0 at LSB
    return "".join("%08x" % int(x) for x in reversed(u(a)))
with open(sys.argv[1], "w") as f:
    for hd in range(16):
        f.write("%08x%08x\n" % (int(u(dec[hd:hd+1])[0]), int(u(beta[hd:hd+1])[0])))
        for vec in (k[hd], q[hd], v[hd], o[hd]):
            f.write(row(vec) + "\n")
        for r in range(128):
            f.write(row(S0[hd, r]) + "\n")
        for r in range(128):
            f.write(row(S[hd, r]) + "\n")
print("ok")
