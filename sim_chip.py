"""Benchmark Qwen3.5-0.8B as it would run on the hardwired ROM chip (gen_rom.py design).

Every nn.Linear (attention, DeltaNet projections, MLP, output head) is replaced by the chip's
exact arithmetic: activations rounded to signed 8-bit per token, weights to 4-bit integers in
[-7, 7] (per row, or per group of G columns), integer dot products, one rescale at the end.
float32 holds every partial sum here exactly (|sum| < 127*7*3584 < 2^24), so the torch result
equals the integer result the Verilog lanes compute; `cosim` checks that against the RTL.

Not on the chip in this model (kept in float, as small side units would handle them):
embeddings lookup, RMSNorm, rotary, attention softmax / DeltaNet recurrence, conv1d (6144x4).

Usage: sim_chip.py [n_windows]
"""

import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models/qwen3.5-0.8b")
WIKI = os.path.join(HERE, "data/wikitext-2-raw-v1/test-00000-of-00001.parquet")
CHUNK = 1024  # columns per ROM block = cycles per matrix-vector product
GHZ = 1.0  # clock met by the ASAP7 layout of the 64x1024 block
UM2_PER_WEIGHT = 4859.28 / 65536  # ASAP7 placed standard-cell area of that block

torch.set_grad_enabled(False)


class ChipLinear(torch.nn.Module):
    def __init__(self, lin, group, abits=8):
        super().__init__()
        w = lin.weight.data.float()
        out, inp = w.shape
        g = inp if group is None else group
        assert inp % g == 0
        wg = w.view(out, inp // g, g)
        scale = wg.abs().amax(-1, keepdim=True) / 7.0
        scale[scale == 0] = 1.0
        self.q = torch.clamp(torch.round(wg / scale), -7, 7)  # 4-bit integers, as in rom.hex
        self.scale = scale.squeeze(-1)  # out x groups
        self.out, self.inp, self.g = out, inp, g
        self.bias = lin.bias
        self.abits = abits

    def forward(self, x):
        if self.abits is None:  # software reference: activations stay in floating point
            xq, sx = x, torch.ones_like(x[..., :1])
        else:
            lim = 2 ** (self.abits - 1) - 1
            sx = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / lim
            xq = torch.clamp(torch.round(x / sx), -lim, lim)  # signed activations, abits wide
        xg = xq.reshape(-1, self.inp // self.g, self.g)
        k = self.inp // self.g
        step = max(1, (64 << 20) // (self.out * k))  # tokens per chunk, keeps partial sums < 256 MB
        ys = []
        for i in range(0, xg.shape[0], step):
            part = torch.einsum("tkg,okg->tok", xg[i:i + step], self.q)  # exact integer partial sums
            ys.append((part * self.scale).sum(-1))
        y = torch.cat(ys).view(*x.shape[:-1], self.out) * sx
        return y if self.bias is None else y + self.bias


def chipify(model, group, abits=8):
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(mod, cname, ChipLinear(child, group, abits))
    return model


def load(group=None, chip=True, abits=8):
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    m.eval()
    if chip:
        # The output head is tied to the embedding; give the head its own copy before quantising.
        m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.data.clone())
        chipify(m, group, abits)
    return m


def windows(tok, n, L=512):
    text = "\n\n".join(pq.read_table(WIKI).column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids[0]
    return [ids[i * L:(i + 1) * L] for i in range(n)]


def evaluate(m, wins, ref_top=None):
    nll, count, tops, agree = 0.0, 0, [], 0
    for w in wins:
        logits = m(w[None]).logits[0, :-1]
        nll += torch.nn.functional.cross_entropy(logits, w[1:], reduction="sum").item()
        count += len(w) - 1
        tops.append(logits.argmax(-1))
    if ref_top is not None:
        agree = sum((a == b).sum().item() for a, b in zip(tops, ref_top)) / count
    return math.exp(nll / count), tops, agree


def generate(m, tok, prompt, n=40):
    ids = tok(prompt, return_tensors="pt").input_ids
    out = m.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def cosim(m_chip, tok):
    """Feed real layer-0 gate_proj activations into the Verilog ROM block (rows 0..63)."""
    d = os.path.join(HERE, "rom/cosim")
    os.makedirs(d, exist_ok=True)
    src = os.path.join(HERE, "rom/r64c1024")
    for f in ("romblock.v", "rom.hex", "tb.v"):
        open(os.path.join(d, f), "w").write(open(os.path.join(src, f)).read())
    lin = m_chip.model.layers[0].mlp.gate_proj
    cap = {}
    def grab(mod, a, o):
        cap.setdefault("x", a[0].detach())

    h = lin.register_forward_hook(grab)
    ids = tok("Hardwired weights turn a language model into a circuit.", return_tensors="pt").input_ids
    m_chip(ids)
    h.remove()
    x = cap["x"][0][:8]  # 8 real tokens, 1024 features each
    sx = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0
    xq = torch.clamp(torch.round(x / sx), -127, 127).long()
    q = lin.q.view(lin.out, lin.inp)[:64].long()
    y = xq @ q.T  # what the chip must output
    ow = 8 + 3 + 10 + 1
    with open(os.path.join(d, "x.hex"), "w") as f:
        for v in xq.flatten().tolist():
            f.write(f"{v & 0xFF:02x}\n")
    with open(os.path.join(d, "y.hex"), "w") as f:
        for yv in y.tolist():
            f.write(f"{sum((v & ((1 << ow) - 1)) << (i * ow) for i, v in enumerate(yv)):x}\n")
    subprocess.run(["iverilog", "-g2012", "-o", "sim", "tb.v", "romblock.v"], cwd=d, check=True)
    r = subprocess.run(["vvp", "-n", "sim"], cwd=d, capture_output=True, text=True).stdout
    return r.splitlines()[0]


def chip_model(m):
    """Cycles per token and area for the ROM-lane chip, from the model's own layer list."""
    weights, stages = 0, 0
    for layer in m.model.layers:
        # Matmul stages in order: input projections (parallel) -> output projection ->
        # gate/up (parallel) -> down. Each stage is one matvec over <= CHUNK columns per block.
        stages += 4
    stages += 1  # output head
    for mod in m.modules():
        if isinstance(mod, ChipLinear):
            weights += mod.out * mod.inp
    cycles = stages * CHUNK
    return dict(weights=weights, matmul_stages=stages, cycles_per_token=cycles,
                tokens_per_s_single_user=GHZ * 1e9 / cycles,
                lanes=sum(mod.out * math.ceil(mod.inp / CHUNK) for mod in m.modules() if isinstance(mod, ChipLinear)),
                logic_mm2=weights * UM2_PER_WEIGHT / 1e6)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    tok = AutoTokenizer.from_pretrained(MODEL)
    wins = windows(tok, n)
    prompts = ["The capital of France is", "def fibonacci(n):\n", "Water boils at"]
    res = {}
    t = time.time()
    cache = os.path.join(HERE, f"sim_base_{n}.pt")
    if os.path.exists(cache):
        res["original (float)"], ref = torch.load(cache)
    else:
        base = load(chip=False)
        ppl, ref, _ = evaluate(base, wins)
        res["original (float)"] = dict(ppl=ppl, agree=1.0, gen=[generate(base, tok, p) for p in prompts])
        torch.save((res["original (float)"], ref), cache)
        del base
    print("float", res["original (float)"]["ppl"], time.time() - t, flush=True)
    variants = [("chip: 4-bit per row (current RTL)", None, 8), ("chip: 4-bit, groups of 128", 128, 8),
                ("chip: 4-bit, groups of 32", 32, 8)]
    if len(sys.argv) > 2 and sys.argv[2] == "software":
        variants = [("software 4-bit per row, 16-bit activations", None, None),
                    ("software 4-bit groups of 128, 16-bit activations", 128, None),
                    ("software 4-bit groups of 32, 16-bit activations", 32, None)]
    for label, group, abits in variants:
        t = time.time()
        m = load(group, abits=abits)
        if group is None and abits == 8:
            res["cosim"] = cosim(m, tok)
            res["chip"] = chip_model(m)
            print(res["cosim"], res["chip"], flush=True)
        ppl, _, agree = evaluate(m, wins, ref)
        res[label] = dict(ppl=ppl, agree=agree, gen=[generate(m, tok, p) for p in prompts])
        print(label, ppl, agree, time.time() - t, flush=True)
        del m
    res["tokens_evaluated"] = sum(len(w) - 1 for w in wins)
    json.dump(res, open(os.path.join(HERE, f"sim_results{'_software' if len(sys.argv) > 2 else ''}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
