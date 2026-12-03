"""Vectors for mv_block: R rows of a real Qwen matrix, real activations, expected = golden.Matrix."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import golden as g

F = np.float32
which, R, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.makedirs(out, exist_ok=True)
emb = g.Matrix(g.tensor("embed_tokens.weight"), "chip")
in_norm = g.add(F(1), g.tensor("layers.0.post_attention_layernorm.weight"))
gate = g.Matrix(g.tensor("layers.0.mlp.gate_proj.weight"), "chip")
up = g.Matrix(g.tensor("layers.0.mlp.up_proj.weight"), "chip")
tokens = [785, 6722, 315, 9625, 374, 12095, 13, 576]
hs = [g.rmsnorm(emb.row(t), in_norm) for t in tokens]
if which == "gate":
    M, xs = gate, hs
else:
    M = g.Matrix(g.tensor("layers.0.mlp.down_proj.weight"), "chip")
    xs = [g.mul(g.silu(gate(h)), up(h)) for h in xs] if False else [g.mul(g.silu(gate(h)), up(h)) for h in hs]
C = M.inp
codes = M.codes.transpose(1, 0, 2).reshape(M.out, C)[:R].astype(np.int64)  # rows x cols
enc = (np.abs(codes) | ((codes < 0).astype(np.int64) << 3))
with open(f"{out}/codes.hex", "w") as f:
    for c in range(C):
        f.write("".join("%x" % enc[r, c] for r in reversed(range(R))) + "\n")
sc = M.scale[:, :R]  # groups x rows (fp32 holding bf16 values)
with open(f"{out}/scales.hex", "w") as f:
    for gi in range(sc.shape[0]):
        f.write("".join("%04x" % (int(v) >> 16) for v in reversed(sc[gi].view(np.uint32))) + "\n")
with open(f"{out}/x.hex", "w") as fx, open(f"{out}/sx.hex", "w") as fs, open(f"{out}/y.hex", "w") as fy:
    for x in xs:
        mx = np.max(np.abs(x))
        xq = np.clip(np.rint(g.mul(x, g.mul(F(127), g.recip(mx)))), -127, 127).astype(np.int64)
        sx = g.mul(mx, F(1 / 127))
        y = M(x)[:R]
        for v in xq:
            fx.write("%02x\n" % (int(v) & 0xFF))
        fs.write("%08x\n" % int(np.float32(sx).view(np.uint32)))
        fy.write("".join("%08x" % int(v) for v in reversed(y.view(np.uint32))) + "\n")
open(f"{out}/params.vh", "w").write(f"localparam R = {R}, C = {C}, NV = {len(xs)};\n")
print(which, R, C, len(xs), "vectors")
