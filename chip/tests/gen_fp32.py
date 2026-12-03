"""Random + edge-case vectors for fp32_add / fp32_mul against golden.add / golden.mul."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import golden as g

F = np.float32
rng = np.random.default_rng(1)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200000


def rand_normal(n, emin=1, emax=254):
    s = rng.integers(0, 2, n, dtype=np.uint32) << 31
    e = rng.integers(emin, emax + 1, n, dtype=np.uint32) << 23
    m = rng.integers(0, 1 << 23, n, dtype=np.uint32)
    return (s | e | m).view(F)


a = rand_normal(N); b = rand_normal(N)
# close exponents (realistic sums), cancellation, tiny results, zeros
k = N // 5
a[:k] = rand_normal(k, 100, 150); b[:k] = rand_normal(k, 100, 150)
a[k:2*k] = rand_normal(k, 120, 130); b[k:2*k] = -(a[k:2*k] * F(1 + 1e-6)).astype(F)
a[2*k:3*k] = rand_normal(k, 1, 70); b[2*k:3*k] = rand_normal(k, 1, 70)  # products underflow
a[3*k:3*k+100] = 0; b[3*k+100:3*k+200] = 0
b[3*k+200:3*k+300] = -a[3*k+200:3*k+300]
with np.errstate(all="ignore"):
    sa, ma = g.add(a, b), g.mul(a, b)
ok = np.isfinite(sa) & np.isfinite(ma)  # overflow cases skipped (inf handling not needed by the model)
a, b, sa, ma = a[ok], b[ok], sa[ok], ma[ok]
with open(sys.argv[2], "w") as f:
    for row in zip(a.view(np.uint32), b.view(np.uint32), sa.view(np.uint32), ma.view(np.uint32)):
        f.write("%08x%08x%08x%08x\n" % tuple(int(v) for v in row))
print(len(a), "vectors")
