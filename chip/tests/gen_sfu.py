"""Vectors for the SFU: one input, seven outputs (exp, rsqrt, recip, log, sigmoid, silu, softplus)."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import golden as g

F = np.float32
rng = np.random.default_rng(2)
N = int(sys.argv[1])
x = np.concatenate([rng.uniform(-100, 100, N // 4), rng.normal(0, 3, N // 4),
                    np.exp(rng.uniform(-80, 80, N // 4)) * rng.choice([-1, 1], N // 4),
                    rng.uniform(-1e-3, 1e-3, N // 4)]).astype(F)
x = g.ftz(x)
x = x[x != 0]
ax = np.abs(x)
with np.errstate(all="ignore"):
    outs = [g.exp(x), g.rsqrt(ax), g.recip(x), g.log(ax), g.sigmoid(x), g.silu(x), g.softplus(x)]
with open(sys.argv[2], "w") as f:
    for i in range(len(x)):
        f.write("".join("%08x" % int(v) for v in [x.view(np.uint32)[i]] + [o.view(np.uint32)[i] for o in outs]) + "\n")
print(len(x), "vectors")
