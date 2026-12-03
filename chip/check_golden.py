"""Check the golden model: float mode against transformers, then chip-mode quality.

Usage: check_golden.py float      -> compare logits with transformers on a prompt
       check_golden.py chip N     -> perplexity + next-token agreement on N WikiText tokens, plus a sample
"""

import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import golden

MODEL_DIR = golden.os.path.join(golden.HERE, "../models/qwen3.5-0.8b")
WIKI = golden.os.path.join(golden.HERE, "../data/wikitext-2-raw-v1/test-00000-of-00001.parquet")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)


def hf_logits(ids):
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    with torch.no_grad():
        return m(torch.tensor([ids])).logits[0].numpy()


def run(chip, ids):
    chip.reset()
    return np.stack([chip.step(t) for t in ids])


mode = sys.argv[1]
if mode == "float":
    ids = tok("The capital of France is Paris, and the capital of Japan is").input_ids
    ref = hf_logits(ids)
    t = time.time()
    got = run(golden.Chip("float"), ids)
    print(f"{len(ids)} tokens, {time.time() - t:.1f}s")
    rel = np.abs(got - ref).max() / np.abs(ref).max()
    print("max |diff| / max |logit|:", rel, " top-1 agree:", (got.argmax(-1) == ref.argmax(-1)).mean())
    print("next token golden:", repr(tok.decode(got[-1].argmax())), " transformers:", repr(tok.decode(ref[-1].argmax())))
else:
    n = int(sys.argv[2])
    text = "\n\n".join(pq.read_table(WIKI).column("text").to_pylist())
    ids = tok(text).input_ids[:n]
    ref = hf_logits(ids)
    chip = golden.Chip("chip")
    t = time.time()
    got = run(chip, ids)
    dt = time.time() - t

    def ppl(lg):
        lg = lg[:-1].astype(np.float64)
        lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
        return float(np.exp(np.mean(lse - lg[np.arange(len(lg)), ids[1:]])))

    print(f"{n} tokens, {dt:.0f}s ({dt / n:.2f}s/token in Python)")
    print("perplexity: original", ppl(ref), " chip golden", ppl(got))
    print("next-token agreement with original:", (got[:-1].argmax(-1) == ref[:-1].argmax(-1)).mean())
    prompt = tok.apply_chat_template([{"role": "user", "content": "What is the capital of Japan?"}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt).input_ids
    chip.reset()
    for t_ in p[:-1]:
        chip.step(t_)
    nxt, out = p[-1], []
    for _ in range(30):
        nxt = int(chip.step(nxt).argmax())
        if nxt in (248044, 248046):
            break
        out.append(nxt)
    print("chip golden says:", repr(tok.decode(out)))
