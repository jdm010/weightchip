"""Vectors for attn_engine: real layer-3 attention after N tokens; 8 query heads."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import golden as g
F = np.float32
N = int(sys.argv[2])
cap = {}
orig = g.Chip.attention
def attention(self, i, L, h):
    out = orig(self, i, L, h)
    K, V = self.kv[i]
    qg = L["q"](h).reshape(8, 512)
    q = self.rope(g.rmsnorm(qg[:, :256], L["q_norm"])) if False else None
    cap["K"], cap["V"] = np.stack(K, 0), np.stack(V, 0)  # (T, 2, 256)
    return out
g.Chip.attention = attention
chip = g.Chip("chip", layers=4)
toks = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 4505, 374, 220, 1612][:N]
for t in toks[:-1]:
    chip.step(t)
# last token: recompute layer 3's query exactly as golden, then the per-head outputs
x = chip.head.row(toks[-1])
pos = chip.pos
for i, L in enumerate(chip.L):
    h = g.rmsnorm(x, L["in_norm"])
    if i == 3:
        qg = L["q"](h).reshape(8, 512)
        q = chip.rope(g.rmsnorm(qg[:, :256], L["q_norm"]))
    mix = chip.deltanet(i, L, h) if L["type"] == "linear_attention" else chip.attention(i, L, h)
    x = g.add(x, mix)
    h = g.rmsnorm(x, L["post_norm"])
    x = g.add(x, L["down"](g.mul(g.silu(L["gate"](h)), L["up"](h))))
K, V = cap["K"], cap["V"]
T = K.shape[0]
u = lambda a: np.asarray(a, F).view(np.uint32)
row = lambda a: "".join("%08x" % int(v) for v in reversed(u(a)))
with open(sys.argv[1], "w") as f:
    f.write("%04x\n" % T)
    for hd in range(8):
        kh = hd // 4
        s = g.mul(g.tree_sum(g.mul(K[:, kh], q[hd][None, :])), F(1 / 16))
        e = g.exp(g.add(s, g.neg(np.max(s))))
        p = g.mul(e, g.recip(g.tree_sum(e)))
        o = g.tree_sum(g.mul(V[:, kh], p[:, None]), axis=0)
        f.write(row(q[hd]) + "\n" + row(o) + "\n")
        for t in range(T):
            f.write(row(K[t, kh]) + "\n")
        for t in range(T):
            f.write(row(V[t, kh]) + "\n")
print("T =", T)
