"""Chat with Qwen3.5-0.8B running on the simulated hardwired chip.

Every matrix multiply uses the chip's exact arithmetic (4-bit weights in groups of 32, 8-bit
activations, integer dot products), as in sim_chip.py. Runs on the Mac's CPU, so it is far slower
than the chip would be; the chip design estimate is ~10,000 tokens/s.

Usage: .venv/bin/python chat.py [chip|original]   (default: chip; Ctrl-C or empty line quits)
"""

import sys
import time

import torch
from transformers import AutoTokenizer, TextStreamer

from sim_chip import MODEL, ChipLinear, load


def fast(model):
    """Same chip arithmetic, computed with one float matmul per layer instead of per-group integer
    sums: weights are the chip's 4-bit integers times their group scales, inputs are the chip's
    8-bit values times their scale. Results differ from the integer path only by float rounding."""
    for mod in model.modules():
        if isinstance(mod, ChipLinear):
            mod.w = (mod.q * mod.scale[..., None]).reshape(mod.out, mod.inp)
            del mod.q

            def fwd(x, m=mod):
                sx = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0
                return torch.nn.functional.linear(torch.clamp(torch.round(x / sx), -127, 127) * sx, m.w)

            mod.forward = fwd
    return model


mode = sys.argv[1] if len(sys.argv) > 1 else "chip"
print(f"Loading Qwen3.5-0.8B ({'simulated chip: 4-bit weights, groups of 32, 8-bit activations' if mode == 'chip' else 'original, full precision'})...")
tok = AutoTokenizer.from_pretrained(MODEL)
model = fast(load(group=32, abits=8)) if mode == "chip" else load(chip=False)
streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
history = []
print("Ready. Type a message (empty line to quit).\n")
while True:
    try:
        msg = input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not msg:
        break
    history.append({"role": "user", "content": msg})
    text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids
    print("qwen> ", end="", flush=True)
    t = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=200, do_sample=False, streamer=streamer, repetition_penalty=1.1)
    n = out.shape[1] - ids.shape[1]
    reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    history.append({"role": "assistant", "content": reply})
    print(f"  [{n} tokens in {time.time() - t:.0f}s on the Mac's CPU]\n")
