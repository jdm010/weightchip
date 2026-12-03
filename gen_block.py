"""Hardwire a block of a real LLM weight matrix (W4A8) as pure wiring.

Weights: bf16 from safetensors -> 4-bit symmetric per-output-row integers in [-7, 7].
Each weight is written in canonical signed digit (CSD) form: at most two +-2^k digits
(e.g. 7 = 8 - 1, 6 = 8 - 2, 5 = 4 + 1). Each digit is a wire carrying the 8-bit input,
shifted by k, into the row's adder tree with a + or - sign. Zero weights are no wire.
No multipliers, no weight memory.

Activations: signed 8-bit. Output: exact integer dot product (dequantisation scale is a
single per-row constant, applied outside the block, as in any W4A8 accelerator).

Usage: gen_block.py TENSOR ROWS COLS OUTDIR
Writes OUTDIR/block.v, OUTDIR/top.v, OUTDIR/tb.v, OUTDIR/vectors.hex, OUTDIR/meta.json
"""

import json
import os
import struct
import sys

import numpy as np

MODEL = os.path.join(os.path.dirname(__file__), "models/qwen3.5-0.8b/model.safetensors")
ABITS = 8


def load_tensor(name):
    with open(MODEL, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        meta = header[name]
        start, end = meta["data_offsets"]
        f.seek(8 + n + start)
        raw = f.read(end - start)
    assert meta["dtype"] == "BF16", meta["dtype"]
    u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (u16 << 16).view(np.float32).reshape(meta["shape"])


def quantize4(w):
    scale = np.abs(w).max(axis=1, keepdims=True) / 7.0
    scale[scale == 0] = 1.0
    return np.clip(np.round(w / scale), -7, 7).astype(np.int64), scale


def csd(v):
    """Canonical signed digits of |v| <= 7: list of (sign, shift)."""
    digits, k = [], 0
    while v != 0:
        if v & 1:
            d = 2 - (v & 3)  # +1 or -1, chosen so the next bit becomes 0
            digits.append((d, k))
            v -= d
        v >>= 1
        k += 1
    return digits


def tree(terms, widths):
    """Balanced signed adder tree. terms: expressions, widths: their bit widths."""
    code, level, depth = [], list(zip(terms, widths)), 0
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            (a, wa), (b, wb) = level[i], level[i + 1]
            w = max(wa, wb) + 1
            name = f"t{depth}_{i // 2}"
            code.append(f"  wire signed [{w - 1}:0] {name} = {a} + {b};\n")
            nxt.append((name, w))
        if len(level) % 2:
            nxt.append(level[-1])
        level, depth = nxt, depth + 1
    return "".join(code), level[0]


def gen(q, ow):
    rows, cols = q.shape
    mods, out = [], []
    out.append(f"module block(input [{cols * ABITS - 1}:0] x, output [{rows * ow - 1}:0] y);\n")
    for r in range(rows):
        terms, widths = [], []
        for c in range(cols):
            for sign, k in csd(int(q[r, c])):
                xs = f"$signed(x[{(c + 1) * ABITS - 1}:{c * ABITS}])"
                e = f"({xs} <<< {k})" if k else xs
                terms.append(e if sign > 0 else f"(-{e})")
                widths.append(ABITS + k + 1)
        if terms:
            code, (res, _) = tree(terms, widths)
            body = f"{code}  assign y = {res};\n"
        else:
            body = "  assign y = 0;\n"
        mods.append(f"module row{r}(input [{cols * ABITS - 1}:0] x, output signed [{ow - 1}:0] y);\n{body}endmodule\n")
        out.append(f"  row{r} u{r}(.x(x), .y(y[{(r + 1) * ow - 1}:{r * ow}]));\n")
    out.append("endmodule\n")
    return "".join(out) + "".join(mods)


def main():
    tensor, rows, cols, outdir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    os.makedirs(outdir, exist_ok=True)
    w = load_tensor(tensor)[:rows, :cols]
    q, scale = quantize4(w)
    ow = ABITS + 3 + int(np.ceil(np.log2(cols))) + 1

    # Quantisation sanity check on random inputs (relative error of the matmul).
    rng = np.random.default_rng(0)
    xf = rng.standard_normal((256, cols)).astype(np.float32)
    rel = np.linalg.norm(xf @ (q * scale).T - xf @ w.T) / np.linalg.norm(xf @ w.T)

    open(f"{outdir}/block.v", "w").write(gen(q, ow))
    open(f"{outdir}/top.v", "w").write(
        f"module top(input clk, input [{cols * ABITS - 1}:0] x_in, output reg [{rows * ow - 1}:0] y_out);\n"
        f"  reg [{cols * ABITS - 1}:0] x;\n  wire [{rows * ow - 1}:0] y;\n  block b(.x(x), .y(y));\n"
        "  always @(posedge clk) begin x <= x_in; y_out <= y; end\nendmodule\n"
    )

    # Exact integer reference vectors for the testbench.
    nvec = 200
    xi = rng.integers(-128, 128, size=(nvec, cols), dtype=np.int64)
    yi = xi @ q.T
    with open(f"{outdir}/vectors.hex", "w") as f:
        for xv, yv in zip(xi, yi):
            xpack = sum((int(v) & 0xFF) << (i * ABITS) for i, v in enumerate(xv))
            ypack = sum((int(v) & ((1 << ow) - 1)) << (i * ow) for i, v in enumerate(yv))
            f.write(f"{xpack:x} {ypack:x}\n")
    xw, yw = cols * ABITS, rows * ow
    open(f"{outdir}/tb.v", "w").write(f"""module tb;
  reg [{xw - 1}:0] x; wire [{yw - 1}:0] y;
  block dut(.x(x), .y(y));
  reg [{xw - 1}:0] xs [0:{nvec - 1}]; reg [{yw - 1}:0] ys [0:{nvec - 1}];
  integer i, fd, errors, r;
  initial begin
    fd = $fopen("vectors.hex", "r"); errors = 0;
    for (i = 0; i < {nvec}; i = i + 1) r = $fscanf(fd, "%h %h\\n", xs[i], ys[i]);
    for (i = 0; i < {nvec}; i = i + 1) begin x = xs[i]; #1; if (y !== ys[i]) errors = errors + 1; end
    $display("VECTORS {nvec} MISMATCHES %0d", errors); $finish;
  end
endmodule
""")
    nz = int((q != 0).sum())
    digits = sum(len(csd(int(v))) for v in q.ravel())
    meta = dict(tensor=tensor, rows=rows, cols=cols, weights=rows * cols, nonzero=nz,
                csd_digits=digits, digits_per_weight=digits / (rows * cols), out_bits=ow,
                quant_rel_error=float(rel))
    json.dump(meta, open(f"{outdir}/meta.json", "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
