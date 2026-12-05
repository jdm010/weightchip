"""How many manufacturing defects can a hardwired Qwen3.5-0.8B chip survive?

The chip's weights are mask ROM: every weight is a 4-bit sign-magnitude code (sign bit, 3 magnitude bits)
and every group of 32 weights has a bf16 scale, also in ROM. Manufacturing defects are permanent, so a
defective ROM bit is modelled as stuck at 0 or 1 (equally likely); it only changes the value when the
stuck value differs from the intended one.

Fault types (each injected on its own, at a per-bit or per-row rate p):
  sign       stuck sign bits of weight codes
  magnitude  stuck magnitude bits of weight codes
  code       any bit of weight codes (all of the weight ROM)
  scale      any bit of the bf16 group scales
  line       a line defect: one bit plane of 1,024 consecutive weights of one row stuck at the same value
             (p = defective lines per ROM line)
  lane       a dead row lane: that output of the matrix reads 0 (p = per output row)

Every matrix of the chip is included: all layers' projections and MLPs, and the head; the embedding
reads the same ROM as the head (tied weights), so it sees the same defects. Arithmetic is the chip's
(int8 activations per vector, 4-bit codes, bf16 group scales), computed as one float matmul per matrix.

Usage: defects.py [n_windows] [seeds]   -> defects_results.json
"""

import json
import math
import os
import sys
import time

import torch

from sim_chip import MODEL, WIKI, load, windows  # noqa: F401  (WIKI documents the data path)
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
G = 32
SMAX = 1.0  # scale guard limit: every real group scale of Qwen3.5-0.8B is below this (checked at load)
torch.set_grad_enabled(False)


def bf16_bits(x):
    return (x.float().contiguous().view(torch.int32) >> 16).to(torch.int32) & 0xFFFF


def from_bf16_bits(b):
    return (b.to(torch.int32) << 16).view(torch.float32)


class RomLinear(torch.nn.Module):
    """A matrix as the chip holds it: codes and bf16 scales in ROM, plus a defect-applied weight."""

    def __init__(self, w):
        super().__init__()
        out, inp = w.shape
        wg = w.float().view(out, inp // G, G)
        scale = wg.abs().amax(-1) / 7.0
        scale[scale == 0] = 1.0
        sbits = bf16_bits(scale)
        scale = from_bf16_bits(sbits)
        q = torch.clamp(torch.round(wg / scale[..., None]), -7, 7).to(torch.int8).view(out, inp)
        self.code0 = ((q < 0).to(torch.int8) << 3) | q.abs()  # 4-bit sign-magnitude, as in the ROM
        self.sbits0 = sbits
        self.out, self.inp = out, inp
        self.dead = None
        self.set(self.code0, self.sbits0)

    def set(self, code, sbits, dead=None, clamp=False):
        mag = (code & 7).float()
        q = torch.where((code & 8) != 0, -mag, mag).view(self.out, self.inp // G, G)
        s = from_bf16_bits(sbits)
        if clamp:  # scale guard: a scale that is negative, NaN or above any real scale reads as 0
            s = torch.where((s >= 0) & (s <= SMAX), s, torch.zeros_like(s))
        self.w = (q * s[..., None]).view(self.out, self.inp)
        self.dead = dead

    def forward(self, x):
        sx = x.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127.0
        xq = torch.clamp(torch.round(x / sx), -127, 127)
        y = (xq @ self.w.T) * sx
        if self.dead is not None:
            y[..., self.dead] = 0
        return y


def romify(m):
    roms = []
    for mod in list(m.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear) and child is not m.lm_head:
                r = RomLinear(child.weight.data)
                setattr(mod, name, r)
                roms.append(r)
    head = RomLinear(m.lm_head.weight.data)
    m.lm_head = head
    roms.append(head)
    emb = m.get_input_embeddings()
    return roms, head, emb


def stuck(n, p, gen):
    """Positions of defective bits among n, and their stuck values."""
    k = int(torch.poisson(torch.tensor(float(n) * p), generator=gen).item())
    k = min(k, n)
    pos = torch.randint(0, n, (k,), generator=gen)
    val = torch.randint(0, 2, (k,), generator=gen)
    return pos, val


def apply_bits(flat, bits, pos, val):
    """flat: int tensor of words; pos indexes word*len(bits)+i; sets that bit to val."""
    nb = len(bits)
    word, which = pos // nb, pos % nb
    b = torch.tensor(bits, dtype=flat.dtype)[which]
    one = torch.ones_like(b) << b
    cur = flat[word]
    flat[word] = torch.where(val.to(torch.bool), cur | one, cur & ~one)


def inject(r, kind, p, gen):
    code = r.code0.clone().view(-1)
    sbits = r.sbits0.clone().view(-1)
    dead = None
    changed = 0
    if kind in ("sign", "magnitude", "code"):
        bits = {"sign": [3], "magnitude": [0, 1, 2], "code": [0, 1, 2, 3]}[kind]
        pos, val = stuck(code.numel() * len(bits), p, gen)
        before = code.clone()
        apply_bits(code, bits, pos, val)
        changed = int((code != before).sum())
    elif kind in ("scale", "scale_guarded"):
        pos, val = stuck(sbits.numel() * 16, p, gen)
        before = sbits.clone()
        apply_bits(sbits, list(range(16)), pos, val)
        changed = int((sbits != before).sum())
    elif kind == "line":
        L = 1024
        lines_per_row = math.ceil(r.inp / L)
        nlines = r.out * lines_per_row * 4
        pos, val = stuck(nlines, p, gen)
        c2 = code.view(r.out, r.inp)
        before = c2.clone()
        for l, v in zip(pos.tolist(), val.tolist()):
            bit, rest = l % 4, l // 4
            row, seg = rest // lines_per_row, rest % lines_per_row
            sl = c2[row, seg * L:(seg + 1) * L]
            c2[row, seg * L:(seg + 1) * L] = (sl | (1 << bit)) if v else (sl & ~(1 << bit))
        changed = int((c2 != before).sum())
    elif kind == "lane":
        k = int(torch.poisson(torch.tensor(r.out * p), generator=gen).item())
        if k:
            dead = torch.randperm(r.out, generator=gen)[:k]
        changed = 0 if dead is None else len(dead)
    r.set(code.view(r.out, r.inp), sbits.view(r.out, -1), dead, clamp=kind == "scale_guarded")
    return changed


def refresh_embedding(head, emb):
    emb.weight.data = head.w  # same ROM rows; a dead head lane does not affect the embedding read


GAP = 1.0  # a position counts as confident if the defect-free chip's top token leads by more than this (logits)


def evaluate(m, wins, ref):
    """Perplexity, and the share of confident positions whose top token is unchanged.

    The chip rounds activations to int8, so a vanishingly small change anywhere (even one matrix scaled by
    1 + 1e-6) flips the top token at near-ties: ~6% of all positions here. Agreement is therefore measured
    only where the defect-free top token leads by more than GAP, where that control flips none."""
    nll, count, agree, conf = 0.0, 0, 0, 0
    out = []
    for i, w in enumerate(wins):
        logits = m(w[None]).logits[0, :-1]
        nll += torch.nn.functional.cross_entropy(logits, w[1:], reduction="sum").item()
        count += len(w) - 1
        t = logits.argmax(-1)
        if ref is None:
            v = logits.topk(2, -1).values
            out.append((t, (v[:, 0] - v[:, 1]) > GAP))
        else:
            rt, mask = ref[i]
            agree += (t == rt)[mask].sum().item()
            conf += mask.sum().item()
    return math.exp(nll / count), out, (agree / conf if ref is not None else 1.0)


PROMPTS = [("The capital of Japan is", "Tokyo"), ("The capital of France is", "Paris"),
           ("Water boils at a temperature of", "100")]


def answers(m, tok):
    out = []
    for p, want in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids
        g = m.generate(ids, max_new_tokens=12, do_sample=False)
        text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
        out.append((text, want in text))
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    kinds = sys.argv[3].split(",") if len(sys.argv) > 3 else ["code", "sign", "magnitude", "scale", "line", "lane"]
    rates = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    outp = os.path.join(HERE, sys.argv[5] if len(sys.argv) > 5 else "defects_results.json")
    tok = AutoTokenizer.from_pretrained(MODEL)
    wins = windows(tok, n)
    m = load(chip=False)
    roms, head, emb = romify(m)
    refresh_embedding(head, emb)
    smax = max(from_bf16_bits(r.sbits0).max().item() for r in roms)
    assert smax < SMAX, smax
    print(f"largest real group scale {smax:.4g} (guard limit {SMAX})", flush=True)
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    res["meta"] = dict(windows=n, tokens=sum(len(w) - 1 for w in wins), seeds=seeds,
                       weight_bits=sum(r.code0.numel() * 4 for r in roms),
                       scale_bits=sum(r.sbits0.numel() * 16 for r in roms),
                       rows=sum(r.out for r in roms))
    t = time.time()
    ppl0, ref, _ = evaluate(m, wins, None)
    res["clean"] = dict(ppl=ppl0, answers=answers(m, tok))
    res["clean"]["confident_share"] = sum(mk.sum().item() for _, mk in ref) / res["meta"]["tokens"]
    print(f"clean ppl {ppl0:.3f} {res['clean']['answers']} ({time.time() - t:.0f}s)", flush=True)
    # control: a change no defect could be that small; shows the near-tie noise floor of the metrics
    roms[len(roms) // 2].w = roms[len(roms) // 2].w * (1 + 1e-6)
    ppl, _, agree = evaluate(m, wins, ref)
    res["control"] = dict(ppl=ppl, agree=agree)
    roms[len(roms) // 2].set(roms[len(roms) // 2].code0, roms[len(roms) // 2].sbits0)
    print(f"control ppl {ppl:.3f} confident agree {agree:.4f}", flush=True)
    json.dump(res, open(outp, "w"), indent=1)
    for kind in kinds:
        for p in rates:
            key = f"{kind} {p:g}"
            if key in res and len(res[key]) >= seeds:
                continue
            runs = []
            for s in range(seeds):
                t = time.time()
                gen = torch.Generator().manual_seed(1000 * s + 7)
                changed = sum(inject(r, kind, p, gen) for r in roms)
                refresh_embedding(head, emb)
                ppl, _, agree = evaluate(m, wins, ref)
                ans = answers(m, tok)
                runs.append(dict(changed=changed, ppl=ppl, agree=agree, answers=ans))
                print(f"{key:18s} seed {s}: changed {changed:>10,}  ppl {ppl:10.3f}  agree {agree:.3f}  "
                      f"{sum(a[1] for a in ans)}/3 correct  {ans[0][0]!r}  ({time.time() - t:.0f}s)", flush=True)
            res[key] = runs
            json.dump(res, open(outp, "w"), indent=1)
    for r in roms:
        r.set(r.code0, r.sbits0)


if __name__ == "__main__":
    main()
