"""The instruction-set program must reproduce golden.Chip.step bit for bit."""
import time
import numpy as np
import golden, isa

chip = golden.Chip("chip")
prog = isa.build(chip)
print(len(prog.ins), "instructions per token,", prog.size * 4 / 1e6, "MB scratch")
ops = {}
for I in prog.ins:
    ops[I.op] = ops.get(I.op, 0) + 1
print(ops)
mach = isa.Machine(chip, prog)
tokens = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315]
chip.reset()
t = time.time()
bad = 0
for tok in tokens:
    a = chip.step(tok)
    b = mach.run(tok)
    same = np.array_equal(a.view(np.uint32), b.view(np.uint32))
    bad += not same
    if not same:
        print("token", tok, "max diff", np.abs(a - b).max())
print(f"TOKENS {len(tokens)} BIT-EXACT {len(tokens) - bad}  ({time.time() - t:.0f}s)")
